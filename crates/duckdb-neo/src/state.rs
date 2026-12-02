//! Connection state: data that extensions attach to a connection under a key, e.g. per-session settings.
//!
//! A state lives until it is removed or its connection is destroyed. Reach it through
//! [`HasState::state`], implemented for [`Connection`] and [`Context`], so callbacks see the state of
//! the connection they run on. Keys are case-sensitive and shared by everything on the connection,
//! DuckDB's own extensions included: prefix them with the extension name, e.g. `my_extension.session`.

use std::{ffi::c_void, ptr};

use crate::{
    Error, Result,
    builder_helpers::{callback_trampoline, downcast_stored, into_stored_opaque},
    connection::{Connection, Context},
    error::check_api_call,
    ffi,
    raw::RawExt,
};

mod sealed {
    pub trait Sealed {}
}

/// Gives access to the states of a connection; implemented for [`Connection`] and [`Context`].
///
/// The `_raw` methods work on the user data pointer of any state, also one registered through the C API.
/// For the states of this crate, use the typed methods of [`State`] instead.
pub trait HasState: sealed::Sealed {
    /// Look up the user data of the state under `key`: `None` if there is none, a NULL pointer if it set none.
    fn get_state_raw(&self, key: &str) -> Result<Option<*mut c_void>>;

    /// Return the user data of the state under `key`, creating the state with `init` if there is none.
    ///
    /// # Safety
    /// `init` must be sound to call with `init_user_data`, and the context and state handles DuckDB passes.
    unsafe fn get_or_create_state_raw(
        &self,
        key: &str,
        init: ffi::duckdb_v2_context_state_init_callback_fn,
        init_user_data: *mut c_void,
    ) -> Result<*mut c_void>;

    /// Remove the state under `key`, destroying its user data; a key without state is not an error.
    ///
    /// # Safety
    /// No pointer or reference to the state's data may be used afterwards, on any thread.
    unsafe fn remove_state(&self, key: &str) -> Result<()>;

    /// Borrow the states of the connection.
    fn state(&self) -> State<'_>
    where
        Self: Sized,
    {
        State { handle: self }
    }
}

impl sealed::Sealed for Connection {}
impl sealed::Sealed for Context {}

macro_rules! impl_has_state {
    ($type:ty, $get:path, $get_or_create:path, $remove:path) => {
        impl HasState for $type {
            fn get_state_raw(&self, key: &str) -> Result<Option<*mut c_void>> {
                // DuckDB leaves `data` untouched when there is no state.
                let mut data = ptr::null_mut();
                let found = check_api_call!(
                    $get,
                    self.raw(),
                    key.as_ptr().cast(),
                    key.len() as ffi::idx_t,
                    RET,
                    &raw mut data
                )?;
                Ok(found.then_some(data))
            }

            unsafe fn get_or_create_state_raw(
                &self,
                key: &str,
                init: ffi::duckdb_v2_context_state_init_callback_fn,
                init_user_data: *mut c_void,
            ) -> Result<*mut c_void> {
                check_api_call!(
                    $get_or_create,
                    self.raw(),
                    key.as_ptr().cast(),
                    key.len() as ffi::idx_t,
                    init,
                    init_user_data,
                    RET
                )
            }

            unsafe fn remove_state(&self, key: &str) -> Result<()> {
                check_api_call!($remove, self.raw(), key.as_ptr().cast(), key.len() as ffi::idx_t)
            }
        }
    };
}

impl_has_state!(
    Connection,
    ffi::duckdb_v2_connection_get_state,
    ffi::duckdb_v2_connection_get_or_create_state,
    ffi::duckdb_v2_connection_remove_state
);

impl_has_state!(
    Context,
    ffi::duckdb_v2_context_get_state,
    ffi::duckdb_v2_context_get_or_create_state,
    ffi::duckdb_v2_context_remove_state
);

/// The states of a connection, borrowed from the connection or the context of a callback.
///
/// The data of a state is shared by every thread working for the connection, so it must be `Send + Sync`;
/// change it through interior mutability.
#[derive(Clone, Copy)]
pub struct State<'conn> {
    handle: &'conn dyn HasState,
}

impl std::fmt::Debug for State<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("State").finish_non_exhaustive()
    }
}

fn data_of<'a, T: 'static>(data: *mut c_void, key: &str) -> Result<&'a T> {
    // SAFETY: states of this API store a `Stored`, which lives until the state is removed; keys of other
    // states must not collide, see the module notes.
    unsafe { downcast_stored(data, format_args!("connection state '{key}'")) }
}

impl<'conn> State<'conn> {
    /// Look up the data of the state under `key`; `None` if there is none.
    /// Fails if the state holds data of another type than `T`.
    pub fn get<T: Send + Sync + 'static>(&self, key: &str) -> Result<Option<&'conn T>> {
        self.handle
            .get_state_raw(key)?
            .map(|data| data_of(data, key))
            .transpose()
    }

    /// Return the data of the state under `key`, creating the state with `init` if there is none.
    ///
    /// Racing callers may each run their `init`, but all receive the state registered first; `init` may use the
    /// context, state functions included. Fails if the state holds data of another type than `T`.
    pub fn get_or_create<T: Send + Sync + 'static, F: FnOnce(&Context) -> Result<T>>(
        &self,
        key: &str,
        init: F,
    ) -> Result<&'conn T> {
        let mut init = Some(init);
        let trampoline: ffi::duckdb_v2_context_state_init_callback_fn = callback_trampoline! {
            F = StateInit,
            args = (context, user_data: *mut c_void, state: ffi::duckdb_v2_context_state_handle),
            exec = init_callback,
        };
        // SAFETY: `init_callback` takes the `Option<F>` passed with it, which outlives the call.
        let data = unsafe {
            self.handle
                .get_or_create_state_raw(key, trampoline, (&raw mut init).cast())
        }?;
        data_of(data, key)
    }

    /// Remove the state under `key`, dropping its data; a key without state is not an error.
    ///
    /// # Safety
    /// No reference returned for the state may be used afterwards, on any thread.
    pub unsafe fn remove(&self, key: &str) -> Result<()> {
        unsafe { self.handle.remove_state(key) }
    }
}

/// The init of [`State::get_or_create`], naming its data type so that the trampoline needs one generic.
trait StateInit {
    type Data: Send + Sync + 'static;

    fn init(self, context: &Context) -> Result<Self::Data>;
}

impl<T: Send + Sync + 'static, F: FnOnce(&Context) -> Result<T>> StateInit for F {
    type Data = T;

    fn init(self, context: &Context) -> Result<T> {
        self(context)
    }
}

fn init_callback<F: StateInit>(
    context: &Context,
    user_data: *mut c_void,
    state: ffi::duckdb_v2_context_state_handle,
) -> Result<()> {
    // SAFETY: `get_or_create` passes its `Option<F>`, borrowed for the duration of the call.
    let init = unsafe { user_data.cast::<Option<F>>().as_mut() }
        .ok_or_else(|| Error::internal("connection state init without a closure"))?
        .take()
        .ok_or_else(|| Error::internal("connection state init called twice"))?;
    let data = init.init(context)?;
    check_api_call!(
        ffi::duckdb_v2_context_state_set_user_data,
        state,
        &mut into_stored_opaque(data)
    )
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
