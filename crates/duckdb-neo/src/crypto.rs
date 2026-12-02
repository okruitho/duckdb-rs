//! Crypto providers, which replace DuckDB's built-in cryptography.
//!
//! A provider serves the AES ciphers and random bytes of encrypted databases and Parquet encryption.
//! Implement [`CryptoProviderCallbacks`] and register it with a [`CryptoProviderBuilder`] before the
//! instance first uses its crypto provider. Hashing and HMAC are optional and enabled with
//! [`with_hash`](CryptoProviderBuilder::with_hash) and [`with_hmac`](CryptoProviderBuilder::with_hmac);
//! DuckDB's built-in implementation serves every function they do not declare.

use std::{ffi::c_void, ptr, slice};

use crate::{
    Result,
    builder_helpers::{
        OpaqueHandle, callback_trampoline, drop_opaque, ffi_enum_redeclaration, handle_unwind, register_callback,
    },
    error::{Error, check_api_call},
    ffi,
    handles::{CryptoProviderBuilderHandle, CryptoProviderBuilderLink},
    raw::RawExt,
};

ffi_enum_redeclaration! {
    /// A cipher: an algorithm together with its mode of operation.
    pub enum CryptoCypher <- ffi::DUCKDB_V2_CRYPTO_CIPHER {
        /// AES-GCM: 12-byte IV, optional additional authenticated data, 16-byte authentication tag.
        AesGcm = DUCKDB_V2_CRYPTO_CIPHER_AES_GCM,
        /// AES-CTR: 16-byte IV (the initial counter block), no authentication tag.
        AesCtr = DUCKDB_V2_CRYPTO_CIPHER_AES_CTR,
    }
}

ffi_enum_redeclaration! {
    /// The direction of a cipher stream.
    pub enum CryptoMode <- ffi::DUCKDB_V2_CRYPTO_MODE {
        Encrypt = DUCKDB_V2_CRYPTO_MODE_ENCRYPT,
        Decrypt = DUCKDB_V2_CRYPTO_MODE_DECRYPT,
    }
}

ffi_enum_redeclaration! {
    /// A hash function, for hashing and HMAC.
    pub enum HashFunction <- ffi::DUCKDB_V2_CRYPTO_HASH_FUNCTION {
        /// MD5. Not collision resistant; for legacy formats only.
        Md5 = DUCKDB_V2_CRYPTO_HASH_MD5,
        /// SHA-1. Not collision resistant; for legacy formats only.
        Sha1 = DUCKDB_V2_CRYPTO_HASH_SHA1,
        Sha256 = DUCKDB_V2_CRYPTO_HASH_SHA256,
    }
}

impl HashFunction {
    /// Return the size in bytes of the function's digest, which is also the size of its HMAC.
    pub fn digest_size(self) -> usize {
        match self {
            HashFunction::Md5 => 16,
            HashFunction::Sha1 => 20,
            HashFunction::Sha256 => 32,
        }
    }
}

fn provider<'a, T: CryptoProviderCallbacks>(user_data: *mut c_void) -> Result<&'a T> {
    // SAFETY: `build` sets the user data to a `T` that DuckDB keeps alive while it calls the provider.
    unsafe { user_data.cast::<T>().as_ref() }.ok_or_else(|| Error::internal("crypto provider user data is NULL"))
}

fn stream<'a, T: CryptoProviderCallbacks>(stream: *mut c_void) -> Result<&'a mut T::Stream> {
    // SAFETY: `create_callback` boxed a `T::Stream`, and DuckDB never uses one stream concurrently.
    unsafe { stream.cast::<T::Stream>().as_mut() }.ok_or_else(|| Error::internal("crypto stream is NULL"))
}

fn bytes<'a>(data: *const u8, length: ffi::idx_t, name: &str) -> Result<&'a [u8]> {
    if length == 0 {
        return Ok(&[]);
    }
    if data.is_null() {
        return Err(Error::internal(format!("crypto callback received a NULL {name}")));
    }
    // SAFETY: DuckDB passes `length` readable bytes that stay valid during the callback.
    Ok(unsafe { slice::from_raw_parts(data, length as usize) })
}

fn bytes_mut<'a>(data: *mut u8, length: ffi::idx_t, name: &str) -> Result<&'a mut [u8]> {
    if length == 0 {
        return Ok(&mut []);
    }
    if data.is_null() {
        return Err(Error::internal(format!("crypto callback received a NULL {name}")));
    }
    // SAFETY: DuckDB passes `length` writable bytes that nothing else accesses during the callback.
    Ok(unsafe { slice::from_raw_parts_mut(data, length as usize) })
}

fn create_callback<T: CryptoProviderCallbacks>(
    user_data: *mut c_void,
    cipher: ffi::DUCKDB_V2_CRYPTO_CIPHER,
    mode: ffi::DUCKDB_V2_CRYPTO_MODE,
    key: *const u8,
    key_length: ffi::idx_t,
    stream: *mut *mut c_void,
) -> Result<()> {
    if stream.is_null() {
        return Err(Error::internal("crypto callback received a NULL stream slot"));
    }
    let created = T::create(
        provider::<T>(user_data)?,
        cipher.try_into()?,
        mode.try_into()?,
        bytes(key, key_length, "key")?,
    )?;

    // SAFETY: `stream` is a valid slot; `destroy_callback` frees the box.
    unsafe { stream.write(Box::into_raw(Box::new(created)).cast()) };
    Ok(())
}

fn init_callback<T: CryptoProviderCallbacks>(
    user_data: *mut c_void,
    stream: *mut c_void,
    iv: *const u8,
    iv_length: ffi::idx_t,
    aad: *const u8,
    aad_length: ffi::idx_t,
) -> Result<()> {
    T::init(
        provider::<T>(user_data)?,
        self::stream::<T>(stream)?,
        bytes(iv, iv_length, "IV")?,
        bytes(aad, aad_length, "AAD")?,
    )
}

fn update_callback<T: CryptoProviderCallbacks>(
    user_data: *mut c_void,
    stream: *mut c_void,
    in_: *const u8,
    in_length: ffi::idx_t,
    out: *mut u8,
    out_capacity: ffi::idx_t,
    out_length: *mut ffi::idx_t,
) -> Result<()> {
    if out_length.is_null() {
        return Err(Error::internal("crypto callback received a NULL output length"));
    }
    if out_capacity < in_length {
        return Err(Error::invalid_parameter(
            "crypto output buffer is smaller than the input",
        ));
    }
    if in_length > 0 && (in_.is_null() || out.is_null()) {
        return Err(Error::internal("crypto callback received a NULL buffer"));
    }
    // DuckDB mostly encrypts in place; otherwise move the input to the output, which may overlap it.
    if in_length > 0 && in_ != out.cast_const() {
        // SAFETY: both buffers hold at least `in_length` bytes, and `copy` allows them to overlap.
        unsafe { ptr::copy(in_, out, in_length as usize) };
    }

    T::update(
        provider::<T>(user_data)?,
        self::stream::<T>(stream)?,
        bytes_mut(out, in_length, "output")?,
    )?;

    // SAFETY: checked for NULL above.
    unsafe { out_length.write(in_length) };
    Ok(())
}

fn finalize_callback<T: CryptoProviderCallbacks>(
    user_data: *mut c_void,
    stream: *mut c_void,
    tag: *mut u8,
    tag_length: ffi::idx_t,
) -> Result<()> {
    T::finalize(
        provider::<T>(user_data)?,
        self::stream::<T>(stream)?,
        bytes_mut(tag, tag_length, "tag")?,
    )
}

unsafe extern "C" fn destroy_callback<T: CryptoProviderCallbacks>(_user_data: *mut c_void, stream: *mut c_void) {
    // A panic while dropping has no error to be reported on, but must not unwind into DuckDB.
    handle_unwind(
        || {
            // SAFETY: `create_callback` boxed a `T::Stream`, and DuckDB destroys each stream once.
            unsafe { drop_opaque::<T::Stream>(stream) };
            Ok(())
        },
        ptr::null_mut(),
    );
}

fn random_callback<T: CryptoProviderCallbacks>(user_data: *mut c_void, out: *mut u8, length: ffi::idx_t) -> Result<()> {
    T::random(provider::<T>(user_data)?, bytes_mut(out, length, "output")?)
}

fn hash_callback<T: CryptoProviderHashCallback>(
    user_data: *mut c_void,
    function: ffi::DUCKDB_V2_CRYPTO_HASH_FUNCTION,
    in_: *const u8,
    in_length: ffi::idx_t,
    out: *mut u8,
) -> Result<()> {
    let function = HashFunction::try_from(function)?;
    T::hash(
        provider::<T>(user_data)?,
        function,
        bytes(in_, in_length, "input")?,
        bytes_mut(out, function.digest_size() as ffi::idx_t, "digest")?,
    )
}

fn hmac_callback<T: CryptoProviderHmacCallback>(
    user_data: *mut c_void,
    function: ffi::DUCKDB_V2_CRYPTO_HASH_FUNCTION,
    key: *const u8,
    key_length: ffi::idx_t,
    in_: *const u8,
    in_length: ffi::idx_t,
    out: *mut u8,
) -> Result<()> {
    let function = HashFunction::try_from(function)?;
    T::hmac(
        provider::<T>(user_data)?,
        function,
        bytes(key, key_length, "key")?,
        bytes(in_, in_length, "input")?,
        bytes_mut(out, function.digest_size() as ffi::idx_t, "MAC")?,
    )
}

/// Builds a crypto provider and registers it on an instance.
///
/// Registration fails when the instance already has a provider, e.g. when httpfs is loaded.
/// The `force_mbedtls_unsafe` setting still overrides a registered provider.
#[derive(Debug)]
pub struct CryptoProviderBuilder<T: CryptoProviderCallbacks> {
    user_data: OpaqueHandle<T>,
    hash_callback: ffi::duckdb_v2_crypto_provider_hash_callback_fn,
    hash_supports: Vec<HashFunction>,
    hmac_callback: ffi::duckdb_v2_crypto_provider_hmac_callback_fn,
    hmac_supports: Vec<HashFunction>,
}

impl<T: CryptoProviderHashCallback> CryptoProviderBuilder<T> {
    /// Hash with [`CryptoProviderHashCallback`] for the functions in `supports`.
    pub fn with_hash(mut self, supports: &[HashFunction]) -> Self {
        self.hash_supports = supports.to_vec();
        self.hash_callback = callback_trampoline!(
            T = CryptoProviderHashCallback,
            context = none,
            args = (
                user_data: *mut c_void,
                function: ffi::DUCKDB_V2_CRYPTO_HASH_FUNCTION,
                in_: *const u8,
                in_length: ffi::idx_t,
                out: *mut u8,
            ),
            exec = hash_callback,
        );
        self
    }
}

impl<T: CryptoProviderHmacCallback> CryptoProviderBuilder<T> {
    /// Compute HMACs with [`CryptoProviderHmacCallback`] for the functions in `supports`.
    pub fn with_hmac(mut self, supports: &[HashFunction]) -> Self {
        self.hmac_supports = supports.to_vec();
        self.hmac_callback = callback_trampoline!(
            T = CryptoProviderHmacCallback,
            context = none,
            args = (
                user_data: *mut c_void,
                function: ffi::DUCKDB_V2_CRYPTO_HASH_FUNCTION,
                key: *const u8,
                key_length: ffi::idx_t,
                in_: *const u8,
                in_length: ffi::idx_t,
                out: *mut u8,
            ),
            exec = hmac_callback,
        );
        self
    }
}

impl<T: CryptoProviderCallbacks> CryptoProviderBuilder<T> {
    /// Create a builder that serves the ciphers and random bytes with `implementation`.
    pub fn new(implementation: T) -> Self {
        CryptoProviderBuilder {
            user_data: OpaqueHandle::new(implementation),
            hash_callback: None,
            hash_supports: vec![],
            hmac_callback: None,
            hmac_supports: vec![],
        }
    }

    fn build(&self, handle: &CryptoProviderBuilderHandle) -> Result<()> {
        check_api_call!(
            ffi::duckdb_v2_crypto_provider_set_user_data,
            handle.raw(),
            &mut self.user_data.to_handle()
        )?;

        register_callback!(
            T = CryptoProviderCallbacks,
            cb = ffi::duckdb_v2_crypto_provider_set_cipher_create_callback,
            handle = handle.raw(),
            context = none,
            args = (
                user_data: *mut c_void,
                cipher: ffi::DUCKDB_V2_CRYPTO_CIPHER,
                mode: ffi::DUCKDB_V2_CRYPTO_MODE,
                key: *const u8,
                key_length: ffi::idx_t,
                stream: *mut *mut c_void,
            ),
            exec = create_callback,
        )?;

        register_callback!(
            T = CryptoProviderCallbacks,
            cb = ffi::duckdb_v2_crypto_provider_set_cipher_init_callback,
            handle = handle.raw(),
            context = none,
            args = (
                user_data: *mut c_void,
                stream: *mut c_void,
                iv: *const u8,
                iv_length: ffi::idx_t,
                aad: *const u8,
                aad_length: ffi::idx_t,
            ),
            exec = init_callback,
        )?;

        register_callback!(
            T = CryptoProviderCallbacks,
            cb = ffi::duckdb_v2_crypto_provider_set_cipher_update_callback,
            handle = handle.raw(),
            context = none,
            args = (
                user_data: *mut c_void,
                stream: *mut c_void,
                in_: *const u8,
                in_length: ffi::idx_t,
                out: *mut u8,
                out_capacity: ffi::idx_t,
                out_length: *mut ffi::idx_t,
            ),
            exec = update_callback,
        )?;

        register_callback!(
            T = CryptoProviderCallbacks,
            cb = ffi::duckdb_v2_crypto_provider_set_cipher_finalize_callback,
            handle = handle.raw(),
            context = none,
            args = (
                user_data: *mut c_void,
                stream: *mut c_void,
                tag: *mut u8,
                tag_length: ffi::idx_t,
            ),
            exec = finalize_callback,
        )?;

        check_api_call!(
            ffi::duckdb_v2_crypto_provider_set_cipher_destroy_callback,
            handle.raw(),
            Some(destroy_callback::<T>)
        )?;

        register_callback!(
            T = CryptoProviderCallbacks,
            cb = ffi::duckdb_v2_crypto_provider_set_random_callback,
            handle = handle.raw(),
            context = none,
            args = (
                user_data: *mut c_void,
                out: *mut u8,
                length: ffi::idx_t,
            ),
            exec = random_callback,
        )?;

        if self.hash_callback.is_some() {
            let functions: Vec<ffi::DUCKDB_V2_CRYPTO_HASH_FUNCTION> =
                self.hash_supports.iter().map(|&function| function.into()).collect();
            check_api_call!(
                ffi::duckdb_v2_crypto_provider_set_hash_callback,
                handle.raw(),
                self.hash_callback,
                functions.as_ptr(),
                functions.len() as ffi::idx_t
            )?;
        }

        if self.hmac_callback.is_some() {
            let functions: Vec<ffi::DUCKDB_V2_CRYPTO_HASH_FUNCTION> =
                self.hmac_supports.iter().map(|&function| function.into()).collect();
            check_api_call!(
                ffi::duckdb_v2_crypto_provider_set_hmac_callback,
                handle.raw(),
                self.hmac_callback,
                functions.as_ptr(),
                functions.len() as ffi::idx_t
            )?;
        }

        Ok(())
    }

    /// Register the provider as the crypto provider of the instance, for the instance's lifetime.
    #[allow(private_bounds)] // Keep the handle factory private.
    pub fn register<C: CryptoProviderBuilderLink>(self, link: &C) -> Result<()> {
        let handle = link.create_crypto_provider_handle()?;
        self.build(&handle)?;
        link.register_crypto_provider_handle(handle)
    }
}

/// Serves the ciphers and random bytes of a crypto provider.
///
/// DuckDB calls the callbacks from any thread, concurrently, but uses each stream from one thread at a time.
/// A stream is created and initialized, updated any number of times, finalized, and then dropped.
/// An error fails the operation that needed the cryptography, after which DuckDB only drops the stream.
pub trait CryptoProviderCallbacks: Send + Sync + 'static {
    /// The state of one cipher stream.
    type Stream: Send + 'static;

    /// **Create:** start a stream of `cipher` in `mode` with `key`, which is 16, 24 or 32 bytes long.
    /// Every cipher and key length must be supported.
    fn create(&self, cipher: CryptoCypher, mode: CryptoMode, key: &[u8]) -> Result<Self::Stream>;

    /// **Init:** set the IV and, for AES-GCM, the additional authenticated data, which may be empty.
    /// GCM IVs are 12 bytes, or 16 for databases in the legacy v0 format; CTR IVs are 16 bytes.
    fn init(&self, stream: &mut Self::Stream, iv: &[u8], aad: &[u8]) -> Result<()>;

    /// **Update:** encrypt or decrypt the next part of the stream in place.
    fn update(&self, stream: &mut Self::Stream, data: &mut [u8]) -> Result<()>;

    /// **Finalize:** for AES-GCM, write the 16-byte tag when encrypting, or fail when it does not match when
    /// decrypting, e.g. with [`Error::invalid_input`]. `tag` is empty for AES-CTR.
    fn finalize(&self, stream: &mut Self::Stream, tag: &mut [u8]) -> Result<()>;

    /// **Random:** fill `out` with cryptographically secure random bytes, e.g. for IVs and salts.
    fn random(&self, out: &mut [u8]) -> Result<()>;
}

/// Hashes for a crypto provider, enabled with [`CryptoProviderBuilder::with_hash`].
pub trait CryptoProviderHashCallback: CryptoProviderCallbacks {
    /// **Hash:** write the digest of `input` into `out`, which is [`HashFunction::digest_size`] bytes long.
    fn hash(&self, function: HashFunction, input: &[u8], out: &mut [u8]) -> Result<()>;
}

/// HMACs for a crypto provider, enabled with [`CryptoProviderBuilder::with_hmac`].
pub trait CryptoProviderHmacCallback: CryptoProviderCallbacks {
    /// **HMAC:** write the HMAC of `input` under `key` into `out`, which is [`HashFunction::digest_size`] bytes long.
    fn hmac(&self, function: HashFunction, key: &[u8], input: &[u8], out: &mut [u8]) -> Result<()>;
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
