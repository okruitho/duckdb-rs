use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

use crate::{
    Parameters, Result,
    connection::Connection,
    environment::{Environment, StorageLocation},
    error::{DuckDBError, Error, check_api_call},
    ffi,
    instance::Instance,
    raw::RawExt,
};

use super::*;

const KEY: [u8; 16] = [0x42; 16];

/// What [`XorProvider`] saw, shared with the test as the instance owns the provider.
#[derive(Debug, Default)]
struct Stats {
    creates: AtomicUsize,
    drops: AtomicUsize,
    hash_calls: AtomicUsize,
    hmac_calls: AtomicUsize,
    random_calls: AtomicUsize,
    streams: Mutex<Vec<(CryptoCypherType, CryptoMode)>>,
    iv_lengths: Mutex<Vec<usize>>,
    aad_lengths: Mutex<Vec<usize>>,
    fail_init: AtomicBool,
    panic_update: AtomicBool,
    provider_dropped: AtomicBool,
}

/// A toy cipher that XORs with the first key and IV bytes, so results are recognizable.
struct XorProvider(Arc<Stats>);

impl Drop for XorProvider {
    fn drop(&mut self) {
        self.0.provider_dropped.store(true, Ordering::SeqCst);
    }
}

struct XorStream {
    mode: CryptoMode,
    mask: u8,
    stats: Arc<Stats>,
}

impl Drop for XorStream {
    fn drop(&mut self) {
        self.stats.drops.fetch_add(1, Ordering::SeqCst);
    }
}

impl CryptoProviderCallbacks for XorProvider {
    type Stream = XorStream;

    fn create(&self, cipher: CryptoCypherType, mode: CryptoMode, key: &[u8]) -> Result<XorStream> {
        self.0.creates.fetch_add(1, Ordering::SeqCst);
        self.0.streams.lock().unwrap().push((cipher, mode));
        Ok(XorStream {
            mode,
            mask: key[0],
            stats: self.0.clone(),
        })
    }

    fn init(&self, stream: &mut XorStream, iv: &[u8], aad: &[u8]) -> Result<()> {
        self.0.iv_lengths.lock().unwrap().push(iv.len());
        self.0.aad_lengths.lock().unwrap().push(aad.len());
        if self.0.fail_init.load(Ordering::SeqCst) {
            return Err(Error::invalid_input("init failed"));
        }
        stream.mask ^= iv[0];
        Ok(())
    }

    fn update(&self, stream: &mut XorStream, data: &mut [u8]) -> Result<()> {
        if self.0.panic_update.load(Ordering::SeqCst) {
            panic!("update panicked");
        }
        data.iter_mut().for_each(|byte| *byte ^= stream.mask);
        Ok(())
    }

    fn finalize(&self, stream: &mut XorStream, tag: &mut [u8]) -> Result<()> {
        match stream.mode {
            CryptoMode::Encrypt => tag.fill(0xAB),
            CryptoMode::Decrypt if tag.iter().any(|&byte| byte != 0xAB) => {
                return Err(Error::invalid_input("tag mismatch"));
            }
            CryptoMode::Decrypt => {}
        }
        Ok(())
    }

    fn random(&self, out: &mut [u8]) -> Result<()> {
        self.0.random_calls.fetch_add(1, Ordering::SeqCst);
        out.fill(0x5A);
        Ok(())
    }
}

impl CryptoProviderHashCallback for XorProvider {
    fn hash(&self, function: HashFunction, _input: &[u8], out: &mut [u8]) -> Result<()> {
        assert_eq!(out.len(), function.digest_size());
        self.0.hash_calls.fetch_add(1, Ordering::SeqCst);
        out.fill(0x11);
        Ok(())
    }
}

impl CryptoProviderHmacCallback for XorProvider {
    fn hmac(&self, function: HashFunction, key: &[u8], _input: &[u8], out: &mut [u8]) -> Result<()> {
        assert_eq!(out.len(), function.digest_size());
        assert_eq!(key, b"k");
        self.0.hmac_calls.fetch_add(1, Ordering::SeqCst);
        out.fill(0x22);
        Ok(())
    }
}

/// An instance with an [`XorProvider`], or `None` when another provider, e.g. httpfs, owns the slot.
fn setup() -> Result<Option<(Environment, Instance, Arc<Stats>)>> {
    let env = Environment::new()?;
    let instance = env.open(StorageLocation::InMemory)?;
    if has_secure_provider(&instance) {
        return Ok(None);
    }
    let stats = Arc::new(Stats::default());
    CryptoProviderBuilder::new(XorProvider(stats.clone()))
        .with_hash(&[HashFunction::Sha256])
        .with_hmac(&[HashFunction::Sha1])
        .register(&instance)?;
    Ok(Some((env, instance, stats)))
}

fn has_secure_provider(instance: &Instance) -> bool {
    let mut byte = 0_u8;
    check_api_call!(ffi::duckdb_v2_crypto_random_bytes, instance.raw(), &raw mut byte, 1).is_ok()
}

/// One cipher stream through the instance's provider, in place or into a separate buffer.
struct Run<'a> {
    cipher: CryptoCypherType,
    mode: CryptoMode,
    iv: &'a [u8],
    aad: &'a [u8],
    in_place: bool,
}

fn run_cipher(instance: &Instance, run: Run<'_>, input: &[u8], tag: &mut [u8]) -> Result<Vec<u8>> {
    let Run {
        cipher,
        mode,
        iv,
        aad,
        in_place,
    } = run;
    let mut stream = check_api_call!(
        ffi::duckdb_v2_crypto_cipher_create,
        instance.raw(),
        cipher.into(),
        mode.into(),
        KEY.as_ptr(),
        KEY.len() as ffi::idx_t,
        RET
    )?;
    let result = (|| {
        check_api_call!(
            ffi::duckdb_v2_crypto_cipher_init,
            stream,
            iv.as_ptr(),
            iv.len() as ffi::idx_t,
            if aad.is_empty() { std::ptr::null() } else { aad.as_ptr() },
            aad.len() as ffi::idx_t
        )?;
        let mut output = if in_place { input.to_vec() } else { vec![0; input.len()] };
        let in_ptr = if in_place { output.as_ptr() } else { input.as_ptr() };
        let written: ffi::idx_t = check_api_call!(
            ffi::duckdb_v2_crypto_cipher_update,
            stream,
            in_ptr,
            input.len() as ffi::idx_t,
            output.as_mut_ptr(),
            output.len() as ffi::idx_t,
            RET
        )?;
        assert_eq!(written as usize, input.len());
        let tag_ptr = if tag.is_empty() {
            std::ptr::null_mut()
        } else {
            tag.as_mut_ptr()
        };
        check_api_call!(
            ffi::duckdb_v2_crypto_cipher_finalize,
            stream,
            tag_ptr,
            tag.len() as ffi::idx_t
        )?;
        Ok(output)
    })();
    // SAFETY: the stream was created above and is not used afterwards.
    unsafe { ffi::duckdb_v2_crypto_cipher_destroy(&raw mut stream) };
    result
}

fn hash(instance: &Instance, function: HashFunction, data: &[u8]) -> Result<Vec<u8>> {
    let mut digest = [0_u8; 32];
    let length: ffi::idx_t = check_api_call!(
        ffi::duckdb_v2_crypto_hash,
        instance.raw(),
        function.into(),
        data.as_ptr(),
        data.len() as ffi::idx_t,
        digest.as_mut_ptr(),
        digest.len() as ffi::idx_t,
        RET
    )?;
    Ok(digest[..length as usize].to_vec())
}

fn hmac(instance: &Instance, function: HashFunction, key: &[u8], data: &[u8]) -> Result<Vec<u8>> {
    let mut mac = [0_u8; 32];
    let length: ffi::idx_t = check_api_call!(
        ffi::duckdb_v2_crypto_hmac,
        instance.raw(),
        function.into(),
        key.as_ptr(),
        key.len() as ffi::idx_t,
        data.as_ptr(),
        data.len() as ffi::idx_t,
        mac.as_mut_ptr(),
        mac.len() as ffi::idx_t,
        RET
    )?;
    Ok(mac[..length as usize].to_vec())
}

fn query_string(conn: &Connection, sql: &str) -> Result<Option<String>> {
    let mut result = conn.query(sql, Parameters::None)?;
    let chunk = result.next_chunk()?.expect("expected a result chunk");
    Ok(chunk.get_vector_at::<String>(0)?.reader()?.get(0)?.map(str::to_owned))
}

#[test]
fn test_gcm_round_trip() -> Result<()> {
    let Some((_env, instance, stats)) = setup()? else {
        return Ok(());
    };
    let iv = [5_u8; 12];
    let plaintext = b"hello crypto provider";

    for in_place in [true, false] {
        let mut tag = [0_u8; 16];
        let ciphertext = run_cipher(
            &instance,
            Run {
                cipher: CryptoCypherType::AesGcm,
                mode: CryptoMode::Encrypt,
                iv: &iv,
                aad: b"aad",
                in_place,
            },
            plaintext,
            &mut tag,
        )?;
        assert_eq!(ciphertext[0], b'h' ^ 0x42 ^ 5);
        assert_eq!(tag, [0xAB; 16]);

        let decrypted = run_cipher(
            &instance,
            Run {
                cipher: CryptoCypherType::AesGcm,
                mode: CryptoMode::Decrypt,
                iv: &iv,
                aad: b"aad",
                in_place,
            },
            &ciphertext,
            &mut tag,
        )?;
        assert_eq!(decrypted, plaintext);
    }

    assert_eq!(stats.creates.load(Ordering::SeqCst), 4);
    assert_eq!(stats.drops.load(Ordering::SeqCst), 4);
    assert_eq!(*stats.aad_lengths.lock().unwrap(), [3; 4]);
    assert_eq!(
        stats.streams.lock().unwrap()[..2],
        [
            (CryptoCypherType::AesGcm, CryptoMode::Encrypt),
            (CryptoCypherType::AesGcm, CryptoMode::Decrypt)
        ]
    );
    Ok(())
}

#[test]
fn test_ctr_has_no_tag() -> Result<()> {
    let Some((_env, instance, stats)) = setup()? else {
        return Ok(());
    };
    let iv = [3_u8; 16];
    let ciphertext = run_cipher(
        &instance,
        Run {
            cipher: CryptoCypherType::AesCtr,
            mode: CryptoMode::Encrypt,
            iv: &iv,
            aad: &[],
            in_place: true,
        },
        b"counter",
        &mut [],
    )?;
    let decrypted = run_cipher(
        &instance,
        Run {
            cipher: CryptoCypherType::AesCtr,
            mode: CryptoMode::Decrypt,
            iv: &iv,
            aad: &[],
            in_place: false,
        },
        &ciphertext,
        &mut [],
    )?;
    assert_eq!(decrypted, b"counter");
    assert_eq!(*stats.iv_lengths.lock().unwrap(), [16, 16]);
    assert_eq!(*stats.aad_lengths.lock().unwrap(), [0, 0]);
    Ok(())
}

#[test]
fn test_callback_errors_and_panics_surface() -> Result<()> {
    let Some((_env, instance, stats)) = setup()? else {
        return Ok(());
    };
    let iv = [5_u8; 12];

    let mut tag = [0_u8; 16];
    let error = run_cipher(
        &instance,
        Run {
            cipher: CryptoCypherType::AesGcm,
            mode: CryptoMode::Decrypt,
            iv: &iv,
            aad: &[],
            in_place: true,
        },
        b"data",
        &mut tag,
    )
    .unwrap_err();
    assert_eq!(error.code, DuckDBError::InputInvalid);
    assert!(error.message.contains("tag mismatch"), "{}", error.message);

    // A failing init still drops the stream that create made.
    stats.fail_init.store(true, Ordering::SeqCst);
    let error = run_cipher(
        &instance,
        Run {
            cipher: CryptoCypherType::AesGcm,
            mode: CryptoMode::Encrypt,
            iv: &iv,
            aad: &[],
            in_place: true,
        },
        b"data",
        &mut tag,
    )
    .unwrap_err();
    assert_eq!(error.code, DuckDBError::InputInvalid);
    assert!(error.message.contains("init failed"), "{}", error.message);
    stats.fail_init.store(false, Ordering::SeqCst);

    stats.panic_update.store(true, Ordering::SeqCst);
    let error = run_cipher(
        &instance,
        Run {
            cipher: CryptoCypherType::AesGcm,
            mode: CryptoMode::Encrypt,
            iv: &iv,
            aad: &[],
            in_place: true,
        },
        b"data",
        &mut tag,
    )
    .unwrap_err();
    assert_eq!(error.code, DuckDBError::RuntimeInternal);
    assert!(error.message.contains("update panicked"), "{}", error.message);

    assert_eq!(stats.creates.load(Ordering::SeqCst), 3);
    assert_eq!(stats.drops.load(Ordering::SeqCst), 3);
    Ok(())
}

#[test]
fn test_hash_hmac_and_random() -> Result<()> {
    let Some((_env, instance, stats)) = setup()? else {
        return Ok(());
    };

    // Declared functions go to the provider, the others to the built-in implementation.
    assert_eq!(hash(&instance, HashFunction::Sha256, b"abc")?, [0x11; 32]);
    assert_eq!(hash(&instance, HashFunction::Sha256, &[])?, [0x11; 32]);
    assert_eq!(
        hash(&instance, HashFunction::Md5, b"abc")?,
        [
            0x90, 0x01, 0x50, 0x98, 0x3c, 0xd2, 0x4f, 0xb0, 0xd6, 0x96, 0x3f, 0x7d, 0x28, 0xe1, 0x7f, 0x72
        ]
    );
    assert_eq!(stats.hash_calls.load(Ordering::SeqCst), 2);

    assert_eq!(hmac(&instance, HashFunction::Sha1, b"k", b"data")?, [0x22; 20]);
    assert_eq!(hmac(&instance, HashFunction::Sha256, b"k", b"data")?.len(), 32);
    assert_eq!(stats.hmac_calls.load(Ordering::SeqCst), 1);

    let mut random = [0_u8; 8];
    check_api_call!(
        ffi::duckdb_v2_crypto_random_bytes,
        instance.raw(),
        random.as_mut_ptr(),
        random.len() as ffi::idx_t
    )?;
    assert_eq!(random, [0x5A; 8]);
    assert_eq!(stats.random_calls.load(Ordering::SeqCst), 1);

    // SQL hashes through the provider as well.
    let conn = instance.connect()?;
    assert_eq!(query_string(&conn, "SELECT sha256('abc')")?, Some("11".repeat(32)));
    assert_eq!(stats.hash_calls.load(Ordering::SeqCst), 3);
    Ok(())
}

#[test]
fn test_encrypted_database_round_trip() -> Result<()> {
    let Some((_env, instance, stats)) = setup()? else {
        return Ok(());
    };
    let conn = instance.connect()?;
    let dir = tempfile::tempdir().unwrap();

    for cipher in ["GCM", "CTR"] {
        let path = dir.path().join(format!("encrypted_{cipher}.db"));
        let attach = format!(
            "ATTACH '{}' AS enc (ENCRYPTION_KEY 'secret', ENCRYPTION_CIPHER '{cipher}')",
            path.display()
        );
        let random_calls = stats.random_calls.load(Ordering::SeqCst);
        conn.execute(attach.as_str(), Parameters::None)?;
        conn.execute(
            "CREATE TABLE enc.t AS SELECT range i FROM range(1000)",
            Parameters::None,
        )?;
        conn.execute("CHECKPOINT enc", Parameters::None)?;
        conn.execute("DETACH enc", Parameters::None)?;
        assert!(stats.random_calls.load(Ordering::SeqCst) > random_calls);

        conn.execute(attach.as_str(), Parameters::None)?;
        assert_eq!(
            query_string(&conn, "SELECT sum(i)::VARCHAR FROM enc.t")?.as_deref(),
            Some("499500")
        );
        conn.execute("DETACH enc", Parameters::None)?;
    }

    let streams = stats.streams.lock().unwrap();
    for cipher in [CryptoCypherType::AesGcm, CryptoCypherType::AesCtr] {
        for mode in [CryptoMode::Encrypt, CryptoMode::Decrypt] {
            assert!(streams.contains(&(cipher, mode)), "{cipher:?} {mode:?} unused");
        }
    }
    Ok(())
}

#[test]
fn test_registration_rules() -> Result<()> {
    let Some((_env, instance, stats)) = setup()? else {
        return Ok(());
    };

    // Only one provider can be registered; the rejected one is dropped with its handle.
    let rejected = Arc::new(Stats::default());
    assert!(
        CryptoProviderBuilder::new(XorProvider(rejected.clone()))
            .register(&instance)
            .is_err()
    );
    assert!(rejected.provider_dropped.load(Ordering::SeqCst));

    // Without `with_hash`, hashing falls back to the built-in implementation.
    let env = Environment::new()?;
    let other = env.open(StorageLocation::InMemory)?;
    let plain = Arc::new(Stats::default());
    CryptoProviderBuilder::new(XorProvider(plain.clone())).register(&other)?;
    assert_eq!(
        hash(&other, HashFunction::Sha256, b"abc")?[..4],
        [0xba, 0x78, 0x16, 0xbf]
    );
    assert_eq!(plain.hash_calls.load(Ordering::SeqCst), 0);

    // The registered provider lives as long as its instance.
    drop(other);
    assert!(plain.provider_dropped.load(Ordering::SeqCst));
    assert!(!stats.provider_dropped.load(Ordering::SeqCst));
    Ok(())
}
