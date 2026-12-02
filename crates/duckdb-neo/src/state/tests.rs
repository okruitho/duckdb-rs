use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use super::*;
use crate::{
    Parameters,
    bind_arguments::BindArguments,
    environment::{Environment, StorageLocation},
    error::DuckDBError,
    pragma_function::{PragmaExecCallbacks, PragmaFunctionBuilder},
    signature::SignatureBuilder,
};

const KEY: &str = "duckdb_neo.test";
const OTHER: &str = "duckdb_neo.other";

fn open() -> Result<(Environment, Connection)> {
    let env = Environment::new()?;
    let conn = env.open(StorageLocation::InMemory)?.connect()?;
    Ok((env, conn))
}

/// Counts its drops.
struct Tracked(Arc<AtomicUsize>);

impl Drop for Tracked {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

#[test]
fn test_get_or_create_runs_once() -> Result<()> {
    let (_env, conn) = open()?;
    let state = conn.state();
    assert!(state.get::<u64>(KEY)?.is_none());

    let mut calls = 0;
    let first = state.get_or_create(KEY, |_| {
        calls += 1;
        Ok(7_u64)
    })?;
    let second = state.get_or_create(KEY, |_| {
        calls += 1;
        Ok(0_u64)
    })?;
    assert_eq!(calls, 1);
    assert_eq!((*first, *second), (7, 7));
    assert!(std::ptr::eq(first, second), "both share the data");
    assert!(std::ptr::eq(state.get::<u64>(KEY)?.unwrap(), first));
    Ok(())
}

#[test]
fn test_type_mismatch_is_an_error() -> Result<()> {
    let (_env, conn) = open()?;
    let state = conn.state();
    state.get_or_create(KEY, |_| Ok(1_u32))?;

    let error = state.get::<u64>(KEY).unwrap_err();
    assert_eq!(error.code, DuckDBError::InputInvalid);
    assert_eq!(
        error.message,
        "connection state 'duckdb_neo.test' does not hold a `u64`"
    );
    let error = state.get_or_create(KEY, |_| Ok(1_i32)).unwrap_err();
    assert_eq!(error.code, DuckDBError::InputInvalid);
    assert_eq!(state.get::<u32>(KEY)?, Some(&1));
    Ok(())
}

#[test]
fn test_remove_and_connection_drop_release_data() -> Result<()> {
    let (_env, conn) = open()?;
    let drops = Arc::new(AtomicUsize::new(0));
    let state = conn.state();

    state.get_or_create(KEY, |_| Ok(Tracked(drops.clone())))?;
    // SAFETY: no reference to the state's data is kept.
    unsafe { state.remove(KEY) }?;
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    assert!(state.get::<Tracked>(KEY)?.is_none());
    // SAFETY: as above.
    unsafe { state.remove("never there") }?;

    state.get_or_create(KEY, |_| Ok(Tracked(drops.clone())))?;
    drop(conn);
    assert_eq!(drops.load(Ordering::SeqCst), 2);
    Ok(())
}

#[test]
fn test_states_belong_to_one_connection() -> Result<()> {
    let env = Environment::new()?;
    let instance = env.open(StorageLocation::InMemory)?;
    let (first, second) = (instance.connect()?, instance.connect()?);
    first.state().get_or_create(KEY, |_| Ok(1_u8))?;
    assert!(second.state().get::<u8>(KEY)?.is_none());
    assert_eq!(second.state().get_or_create(KEY, |_| Ok(2_u8))?, &2);
    assert_eq!(first.state().get::<u8>(KEY)?, Some(&1));
    Ok(())
}

#[test]
fn test_failing_init_leaves_no_state() -> Result<()> {
    let (_env, conn) = open()?;
    let state = conn.state();

    let error = state
        .get_or_create::<u64, _>(KEY, |_| Err(Error::invalid_input("cannot create")))
        .unwrap_err();
    assert!(error.message.contains("cannot create"), "{error}");
    assert!(state.get::<u64>(KEY)?.is_none());

    let error = state
        .get_or_create::<u64, _>(KEY, |_| panic!("init panicked"))
        .unwrap_err();
    assert!(error.message.contains("init panicked"), "{error}");
    assert!(state.get::<u64>(KEY)?.is_none());

    assert_eq!(state.get_or_create(KEY, |_| Ok(5_u64))?, &5);
    Ok(())
}

#[test]
fn test_init_may_use_state() -> Result<()> {
    let (_env, conn) = open()?;
    let value = conn.state().get_or_create(KEY, |context| {
        let other = context.state().get_or_create(OTHER, |_| Ok(1_u64))?;
        Ok(*other + 1)
    })?;
    assert_eq!(*value, 2);
    assert_eq!(conn.state().get::<u64>(OTHER)?, Some(&1));
    Ok(())
}

/// `PRAGMA rs_read_state` reads the state through its context, and creates [`OTHER`] there.
struct ReadState(Arc<AtomicUsize>);

impl PragmaExecCallbacks for ReadState {
    fn exec(&self, context: &Context, _arguments: BindArguments<'_>) -> Result<()> {
        let state = context.state();
        let value = *state.get::<usize>(KEY)?.expect("created through the connection");
        self.0.store(value, Ordering::SeqCst);
        state.get_or_create(OTHER, |_| Ok(value * 2))?;
        Ok(())
    }
}

#[test]
fn test_context_and_connection_share_states() -> Result<()> {
    let (_env, conn) = open()?;
    conn.state().get_or_create(KEY, |_| Ok(3_usize))?;
    let seen = Arc::new(AtomicUsize::new(0));
    PragmaFunctionBuilder::exec("rs_read_state", SignatureBuilder::new(), ReadState(seen.clone())).register(&conn)?;
    conn.execute("PRAGMA rs_read_state", Parameters::None)?;
    assert_eq!(seen.load(Ordering::SeqCst), 3);
    assert_eq!(conn.state().get::<usize>(OTHER)?, Some(&6));
    Ok(())
}

unsafe extern "C" fn drop_i32(data: *mut c_void) {
    // SAFETY: `raw_init` boxed an `i32`.
    drop(unsafe { Box::from_raw(data.cast::<i32>()) });
}

/// Sets the state's user data to the `i32` behind `user_data`, or none if it is NULL.
unsafe extern "C" fn raw_init(
    _context: ffi::duckdb_v2_context_handle,
    user_data: *mut c_void,
    state: ffi::duckdb_v2_context_state_handle,
    _err: *mut ffi::duckdb_v2_error_info_handle,
) {
    // SAFETY: the tests pass NULL or a live `i32`.
    let Some(&value) = (unsafe { user_data.cast::<i32>().as_ref() }) else {
        return;
    };
    let mut data = ffi::duckdb_v2_opaque {
        ptr: Box::into_raw(Box::new(value)).cast(),
        equals: None,
        destroy: Some(drop_i32),
    };
    // SAFETY: DuckDB passes a state handle valid during the call.
    unsafe { ffi::duckdb_v2_context_state_set_user_data(state, &raw mut data, ptr::null_mut()) };
}

#[test]
fn test_raw_states() -> Result<()> {
    let (_env, conn) = open()?;
    assert!(conn.get_state_raw(KEY)?.is_none());

    let mut value = 42_i32;
    // SAFETY: `raw_init` reads the `i32` passed with it.
    let data = unsafe { conn.get_or_create_state_raw(KEY, Some(raw_init), (&raw mut value).cast()) }?;
    assert_eq!(conn.get_state_raw(KEY)?, Some(data));
    // SAFETY: `raw_init` stored an `i32`, and the state is still registered.
    assert_eq!(unsafe { *data.cast::<i32>() }, 42);

    // A state without user data is found, but holds no data for the typed methods.
    // SAFETY: `raw_init` sets no data for a NULL pointer.
    let data = unsafe { conn.get_or_create_state_raw(OTHER, Some(raw_init), ptr::null_mut()) }?;
    assert!(data.is_null());
    assert_eq!(conn.get_state_raw(OTHER)?, Some(ptr::null_mut()));
    let error = conn.state().get::<i32>(OTHER).unwrap_err();
    assert_eq!(error.code, DuckDBError::InputInvalid);
    assert_eq!(error.message, "connection state 'duckdb_neo.other' holds no data");

    // SAFETY: no pointer to the states' data is used afterwards.
    unsafe {
        conn.remove_state(KEY)?;
        conn.remove_state(OTHER)?;
    }
    assert!(conn.get_state_raw(KEY)?.is_none());

    // The typed data of a state is behind its raw pointer too.
    let typed = conn.state().get_or_create(KEY, |_| Ok(1_u8))?;
    assert!(!conn.get_state_raw(KEY)?.unwrap().is_null());
    assert_eq!(*typed, 1);
    Ok(())
}
