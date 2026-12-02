use crate::raw::RawExt;
use crate::{
    Result,
    crypto::{CryptoCypherType, CryptoMode},
    error::check_api_call,
    ffi,
    instance::Instance,
};
use duckdb_loadable_macros::{AsRaw, DropHandle, FromRaw};

#[derive(Debug, AsRaw, FromRaw, DropHandle)]
#[drop_handle(ffi::duckdb_v2_crypto_cipher_destroy)]
pub struct CryptoCipher {
    pub(crate) handle: ffi::duckdb_v2_crypto_cipher_handle,
}

impl CryptoCipher {
    pub fn create(
        instance: &Instance,
        cipher: CryptoCypherType,
        mode: CryptoMode,
        key: impl AsRef<str>,
    ) -> Result<Self> {
        check_api_call!(
            ffi::duckdb_v2_crypto_cipher_create,
            instance.raw(),
            cipher.into(),
            mode.into(),
            key.as_ref().as_ptr().cast(),
            key.as_ref().len() as u64,
            RET
        )
        .map(|handle| CryptoCipher { handle })
    }

    pub fn init(&self, iv: impl AsRef<[u8]>, aad: impl AsRef<[u8]>) -> Result<()> {
        check_api_call!(
            ffi::duckdb_v2_crypto_cipher_init,
            self.raw(),
            iv.as_ref().as_ptr(),
            iv.as_ref().len() as u64,
            aad.as_ref().as_ptr(),
            aad.as_ref().len() as u64
        )
    }

    pub fn update(&self, input: impl AsRef<[u8]>, output: &mut Vec<u8>) -> Result<()> {
        let new_len = check_api_call!(
            ffi::duckdb_v2_crypto_cipher_update,
            self.raw(),
            input.as_ref().as_ptr(),
            input.as_ref().len() as u64,
            output.as_mut_ptr(),
            output.capacity() as u64,
            RET
        )
        .map(|x| x as usize)?;

        unsafe { output.set_len(new_len) };

        Ok(())
    }

    pub fn finalize(&self, mut tag: impl AsMut<[u8]>) -> Result<()> {
        check_api_call!(
            ffi::duckdb_v2_crypto_cipher_finalize,
            self.raw(),
            tag.as_mut().as_mut_ptr(),
            tag.as_mut().len() as u64
        )
    }
}
