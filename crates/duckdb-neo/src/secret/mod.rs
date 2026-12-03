mod secret_function;

pub use secret_function::*;

use std::marker::PhantomData;

use crate::connection::{Connection, Context, ContextConnection};
use crate::{
    Result, builder_helpers::ffi_enum_redeclaration, connection::HasFactory, error::check_api_call, ffi, value::Value,
};
use crate::{raw::RawExt, str_from_tuple};
use duckdb_loadable_macros::{AsRaw, FromRaw};

ffi_enum_redeclaration! {
    pub enum Property <- ffi::DUCKDB_V2_SECRET_PROPERTY {
        Type = DUCKDB_V2_SECRET_PROPERTY_TYPE,
        Provider = DUCKDB_V2_SECRET_PROPERTY_PROVIDER,
        Name = DUCKDB_V2_SECRET_PROPERTY_NAME,
        Storage = DUCKDB_V2_SECRET_PROPERTY_STORAGE,
        PersistType = DUCKDB_V2_SECRET_PROPERTY_PERSIST_TYPE,
    }
}

ffi_enum_redeclaration! {

    pub enum OnConflict <- ffi::DUCKDB_V2_SECRET_ON_CONFLICT {
        Error = DUCKDB_V2_SECRET_ON_CONFLICT_ERROR,
        Replace = DUCKDB_V2_SECRET_ON_CONFLICT_REPLACE,
        Ignore = DUCKDB_V2_SECRET_ON_CONFLICT_IGNORE,
    }
}

trait HasSecret {
    fn secret_lookup(&self, path: &str, secret_type: &str) -> Result<Option<(Secret<'static>, i64)>>;

    fn get_secret(&self, name: &str) -> Result<Option<Secret<'static>>>;

    fn create(&self, secret: &Secret<'_>, on_conflict: OnConflict) -> Result<Option<Secret<'static>>>;
}

impl HasSecret for Connection {
    fn secret_lookup(&self, path: &str, secret_type: &str) -> Result<Option<(Secret<'static>, i64)>> {
        check_api_call!(
            ffi::duckdb_v2_connection_lookup_secret,
            self.raw(),
            path.as_ptr().cast(),
            path.len() as u64,
            secret_type.as_ptr().cast(),
            secret_type.len() as u64,
            RET,
            RET_2
        )
        .map(|(handle, score)| Secret::owned_or_none(handle).map(|secret| (secret, score)))
    }

    fn get_secret(&self, name: &str) -> Result<Option<Secret<'static>>> {
        check_api_call!(
            ffi::duckdb_v2_connection_get_secret_by_name,
            self.raw(),
            name.as_ptr().cast(),
            name.len() as u64,
            RET
        )
        .map(Secret::owned_or_none)
    }

    fn create(&self, secret: &Secret<'_>, on_conflict: OnConflict) -> Result<Option<Secret<'static>>> {
        check_api_call!(
            ffi::duckdb_v2_connection_create_secret,
            self.raw(),
            secret.raw(),
            on_conflict.into(),
            RET
        )
        .map(Secret::owned_or_none)
    }
}

impl HasSecret for Context {
    fn secret_lookup(&self, path: &str, secret_type: &str) -> Result<Option<(Secret<'static>, i64)>> {
        check_api_call!(
            ffi::duckdb_v2_context_lookup_secret,
            self.raw(),
            path.as_ptr().cast(),
            path.len() as u64,
            secret_type.as_ptr().cast(),
            secret_type.len() as u64,
            RET,
            RET_2
        )
        .map(|(handle, score)| Secret::owned_or_none(handle).map(|secret| (secret, score)))
    }

    fn get_secret(&self, name: &str) -> Result<Option<Secret<'static>>> {
        check_api_call!(
            ffi::duckdb_v2_context_get_secret_by_name,
            self.raw(),
            name.as_ptr().cast(),
            name.len() as u64,
            RET
        )
        .map(Secret::owned_or_none)
    }

    fn create(&self, secret: &Secret<'_>, on_conflict: OnConflict) -> Result<Option<Secret<'static>>> {
        check_api_call!(
            ffi::duckdb_v2_context_create_secret,
            self.raw(),
            secret.raw(),
            on_conflict.into(),
            RET
        )
        .map(Secret::owned_or_none)
    }
}

impl HasSecret for ContextConnection<'_> {
    fn secret_lookup(&self, path: &str, secret_type: &str) -> Result<Option<(Secret<'static>, i64)>> {
        HasSecret::secret_lookup(&**self, path, secret_type)
    }

    fn get_secret(&self, name: &str) -> Result<Option<Secret<'static>>> {
        HasSecret::get_secret(&**self, name)
    }

    fn create(&self, secret: &Secret<'_>, on_conflict: OnConflict) -> Result<Option<Secret<'static>>> {
        HasSecret::create(&**self, secret, on_conflict)
    }
}

/// A key/value secret.
///
/// Secrets built with [`Secret::new`] or returned by a lookup are owned copies, independent of the
/// stored secret. The secrets a create callback receives are borrowed for the duration of the call.
#[derive(Debug, AsRaw, FromRaw)]
pub struct Secret<'a> {
    pub(crate) handle: ffi::duckdb_v2_secret_handle,
    _marker: PhantomData<&'a ()>,
    owned: bool,
}

// SAFETY: an owned secret is a self-contained copy that references no connection or instance; borrowed
// secrets only reach callbacks as a non-`'static` `Secret<'_>`, so they cannot be sent.
unsafe impl Send for Secret<'static> {}

impl Drop for Secret<'_> {
    fn drop(&mut self) {
        if self.owned {
            // SAFETY: an owned handle is not used after drop.
            let code = unsafe { ffi::duckdb_v2_secret_destroy(&mut self.handle) };
            assert!(
                code == ffi::DUCKDB_V2_ERROR::DUCKDB_V2_ERROR_NONE,
                "Failed to destroy Secret: {code:?}"
            );
        }
    }
}

impl Secret<'static> {
    fn owned(handle: ffi::duckdb_v2_secret_handle) -> Self {
        Secret {
            handle,
            _marker: PhantomData,
            owned: true,
        }
    }

    fn owned_or_none(handle: ffi::duckdb_v2_secret_handle) -> Option<Self> {
        (!handle.is_null()).then(|| Secret::owned(handle))
    }

    #[allow(private_bounds)]
    pub fn lookup<C: HasSecret>(link: &C, path: &str, secret_type: &str) -> Result<Option<(Self, i64)>> {
        link.secret_lookup(path, secret_type)
    }

    #[allow(private_bounds)]
    pub fn find<C: HasSecret>(link: &C, name: &str) -> Result<Option<Self>> {
        link.get_secret(name)
    }

    /// Returns the secret that now exists, the existing one with [`OnConflict::Ignore`]. `None` when an ignored
    /// conflict's secret lives in a storage other than the one the request resolved to.
    #[allow(private_bounds)]
    pub fn create<C: HasSecret>(link: &C, secret: &Secret<'_>, on_conflict: OnConflict) -> Result<Option<Self>> {
        link.create(secret, on_conflict)
    }
}

impl Secret<'_> {
    pub fn new<C: HasFactory>(link: &C) -> Result<Self> {
        check_api_call!(ffi::duckdb_v2_secret_create, link.factory()?.raw(), RET).map(|handle| Secret {
            handle,
            _marker: PhantomData,
            owned: true,
        })
    }

    pub fn set_property(&mut self, property: Property, value: &str) -> Result<()> {
        check_api_call!(
            ffi::duckdb_v2_secret_set_property,
            self.handle,
            property.into(),
            value.as_ptr().cast(),
            value.len() as u64
        )
    }

    pub fn property(&self, property: Property) -> Result<&str> {
        check_api_call!(
            ffi::duckdb_v2_secret_get_property,
            self.handle,
            property.into(),
            RET,
            RET_2
        )
        .map(str_from_tuple)
    }

    pub fn value(&self, key: &str) -> Result<Option<Value>> {
        check_api_call!(
            ffi::duckdb_v2_secret_get_value,
            self.handle,
            key.as_ptr().cast(),
            key.len() as u64,
            RET
        )
        .map(|x| if x.is_null() { None } else { Some(x) }.map(|handle| Value { handle }))
    }

    pub fn add_scope(&mut self, scope: &str) -> Result<()> {
        check_api_call!(
            ffi::duckdb_v2_secret_add_scope,
            self.handle,
            scope.as_ptr().cast(),
            scope.len() as u64
        )
    }

    pub fn clear_scopes(&mut self) -> Result<()> {
        check_api_call!(ffi::duckdb_v2_secret_clear_scope, self.handle)
    }

    pub fn scope_count(&self) -> Result<usize> {
        check_api_call!(ffi::duckdb_v2_secret_get_scope_count, self.handle, RET).map(|x| x as usize)
    }

    pub fn scope(&self, index: usize) -> Result<&str> {
        check_api_call!(ffi::duckdb_v2_secret_get_scope, self.handle, index as u64, RET, RET_2).map(str_from_tuple)
    }

    pub fn key_count(&self) -> Result<usize> {
        check_api_call!(ffi::duckdb_v2_secret_get_key_count, self.handle, RET).map(|x| x as usize)
    }

    pub fn key(&self, index: usize) -> Result<&str> {
        check_api_call!(ffi::duckdb_v2_secret_get_key, self.handle, index as u64, RET, RET_2).map(str_from_tuple)
    }

    /// Iterate the scopes, yielding a count or lookup error as an item.
    pub fn scopes(&self) -> impl Iterator<Item = Result<&str>> + '_ {
        let (count, error) = split_count(self.scope_count());
        error.into_iter().chain((0..count).map(move |i| self.scope(i)))
    }

    /// Iterate the keys, yielding a count or lookup error as an item.
    pub fn keys(&self) -> impl Iterator<Item = Result<&str>> + '_ {
        let (count, error) = split_count(self.key_count());
        error.into_iter().chain((0..count).map(move |i| self.key(i)))
    }

    pub fn is_redacted(&self, key: &str) -> Result<bool> {
        check_api_call!(
            ffi::duckdb_v2_secret_is_key_redacted,
            self.handle,
            key.as_ptr().cast(),
            key.len() as u64,
            RET
        )
    }

    pub fn set_value(&mut self, key: &str, value: &Value) -> Result<()> {
        check_api_call!(
            ffi::duckdb_v2_secret_set_value,
            self.handle,
            key.as_ptr().cast(),
            key.len() as u64,
            value.raw()
        )
    }

    pub fn add_redacted_key(&mut self, key: &str) -> Result<()> {
        check_api_call!(
            ffi::duckdb_v2_secret_add_redacted_key,
            self.handle,
            key.as_ptr().cast(),
            key.len() as u64
        )
    }
}

fn split_count<T>(count: Result<usize>) -> (usize, Option<Result<T>>) {
    match count {
        Ok(count) => (count, None),
        Err(error) => (0, Some(Err(error))),
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
