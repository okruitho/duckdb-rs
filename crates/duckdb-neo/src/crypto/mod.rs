use crate::ffi;

mod crypto_builder;
mod crypto_cipher;

ffi_enum_redeclaration! {
    /// A cipher: an algorithm together with its mode of operation.
    pub enum CryptoCypherType <- ffi::DUCKDB_V2_CRYPTO_CIPHER {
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

pub use crypto_builder::*;
pub use crypto_cipher::*;

use crate::builder_helpers::ffi_enum_redeclaration;

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod cipher_tests;
