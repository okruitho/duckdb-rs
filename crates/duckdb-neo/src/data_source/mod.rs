//! Scans that produce the rows of table functions and `COPY FROM`.
//!
//! A data source sets up a scan at execution time and produces its rows, while
//! the function scanning it binds the call. Implement [`DataSourceCallbacks`] to
//! produce output chunks, and wrap the implementation in a [`DataSourceBuilder`]
//! to hand it to a [`TableFunctionBuilder`](crate::table_function::TableFunctionBuilder)
//! or a [`CopyFunctionBuilder`](crate::copy_function::CopyFunctionBuilder).
//!
//! Every other part of a scan is optional and has its own trait, enabled with
//! the matching builder method:
//!
//! | Trait | Builder method | Purpose |
//! |-------|----------------|---------|
//! | [`DataSourceInitGlobalCallbacks`] | [`with_init_global`](DataSourceBuilder::with_init_global) | State shared by all threads, and the thread count |
//! | [`DataSourceInitLocalCallbacks`] | [`with_init_local`](DataSourceBuilder::with_init_local) | State of one scanning thread |
//! | [`DataSourceProgressCallbacks`] | [`with_progress`](DataSourceBuilder::with_progress) | Query progress |
//! | [`DataSourceMetricsCallbacks`] | [`with_metrics`](DataSourceBuilder::with_metrics) | Profiler metrics |
//! | [`DataSourcePartitionDataCallbacks`] | [`with_partition_data`](DataSourceBuilder::with_partition_data) | Batch order and partition values |
//! | [`DataSourceClaimBatchCallbacks`] | [`with_claim_batch`](DataSourceBuilder::with_claim_batch) | Scanning in claimed batches |

use std::{any::Any, ffi::c_void, num::NonZeroUsize};

use crate::{
    Result,
    builder_helpers::{
        OpaqueHandle, callback_trampoline, ffi_enum_redeclaration, get_callback_data, handle_unwind, into_opaque,
        register_callback,
    },
    check_api_call,
    connection::{Context, HasFactory},
    data_chunk::DataChunk,
    error::Error,
    ffi,
    handles::DataSourceHandle,
    raw::RawExt,
    table_function::ColumnIndex,
    value::Value,
};

ffi_enum_redeclaration! {
    /// What an exec call leaves the scan in, set with [`ExecInfo::set_result`].
    pub enum DataSourceExecResult <- ffi::DUCKDB_V2_DATA_SOURCE_RESULT {
        /// The default: rows continue the scan, an empty chunk ends it, or ends the claimed batch.
        Implicit = DUCKDB_V2_DATA_SOURCE_RESULT_IMPLICIT,
        /// The scan goes on. The chunk must have rows.
        HaveMoreOutput = DUCKDB_V2_DATA_SOURCE_RESULT_HAVE_MORE_OUTPUT,
        /// The scan is finished on this thread, also when it claims batches. The chunk must be empty.
        Finished = DUCKDB_V2_DATA_SOURCE_RESULT_FINISHED,
        /// The scan waits for the tasks added with [`ExecInfo::add_task`]. The chunk must be empty.
        Blocked = DUCKDB_V2_DATA_SOURCE_RESULT_BLOCKED,
    }
}

macro_rules! column_accessors {
    ($info:ident, $count:path, $index:path) => {
        impl $info<'_> {
            /// Return the number of columns the scan produces.
            ///
            /// With projection pushdown this is the number of columns the query uses.
            pub fn count(&self) -> Result<usize> {
                check_api_call!($count, *self.handle, RET).map(|count: ffi::idx_t| count as usize)
            }

            /// Return the column that the scan's column at `index` stands for.
            ///
            /// Fails if `index` is out of bounds.
            pub fn get_column_index(&self, index: usize) -> Result<ColumnIndex> {
                check_api_call!($index, *self.handle, index as u64, RET).and_then(ColumnIndex::from_raw)
            }
        }
    };
}

/// Column layout and thread count of a scan, during the init global callback.
#[derive(Debug)]
pub struct InitGlobalInfo<'a> {
    handle: &'a ffi::duckdb_v2_data_source_init_global_info_handle,
}

column_accessors!(
    InitGlobalInfo,
    ffi::duckdb_v2_data_source_init_global_get_column_count,
    ffi::duckdb_v2_data_source_init_global_get_column_index
);

impl InitGlobalInfo<'_> {
    /// Allow up to `max_threads` threads to scan in parallel; the default is one.
    pub fn set_max_threads(&self, max_threads: NonZeroUsize) -> Result<()> {
        check_api_call!(
            ffi::duckdb_v2_data_source_init_global_set_max_threads,
            *self.handle,
            max_threads.get() as u64
        )
    }
}

/// Column layout of a scan, during the init local callback.
#[derive(Debug)]
pub struct InitLocalInfo<'a> {
    handle: &'a ffi::duckdb_v2_data_source_init_local_info_handle,
}

column_accessors!(
    InitLocalInfo,
    ffi::duckdb_v2_data_source_init_local_get_column_count,
    ffi::duckdb_v2_data_source_init_local_get_column_index
);

/// Column layout and outcome of one exec call.
///
/// With projection pushdown enabled, the columns here are the subset of
/// declared columns the query actually uses.
#[derive(Debug)]
pub struct ExecInfo<'a> {
    handle: &'a ffi::duckdb_v2_data_source_exec_info_handle,
}

column_accessors!(
    ExecInfo,
    ffi::duckdb_v2_data_source_exec_get_column_count,
    ffi::duckdb_v2_data_source_exec_get_column_index
);

unsafe extern "C" fn run_task<F: FnOnce() -> Result<()>>(
    data: *mut c_void,
    err: *mut ffi::duckdb_v2_error_info_handle,
) {
    handle_unwind(
        || {
            // SAFETY: `add_task` stores an `Option<F>`, and DuckDB runs each task once on one thread.
            let task = unsafe { data.cast::<Option<F>>().as_mut() }
                .and_then(Option::take)
                .ok_or_else(|| Error::internal("data source task has no closure"))?;
            task()
        },
        err,
    );
}

impl ExecInfo<'_> {
    /// Declare what this call leaves the scan in, checked when the callback returns.
    pub fn set_result(&self, result: DataSourceExecResult) -> Result<()> {
        check_api_call!(ffi::duckdb_v2_data_source_exec_set_result, *self.handle, result.into())
    }

    /// Block the scan on `task`, after which exec runs again, possibly on another thread.
    /// The chunk must stay empty; an error from the task fails the query.
    pub fn add_task<F: FnOnce() -> Result<()> + Send + 'static>(&self, task: F) -> Result<()> {
        check_api_call!(
            ffi::duckdb_v2_data_source_exec_add_task,
            *self.handle,
            Some(run_task::<F>),
            &mut into_opaque(Some(task))
        )
    }

    /// Hand the thread back to DuckDB without ending the scan, by blocking on a task that does nothing.
    pub fn yield_now(&self) -> Result<()> {
        self.add_task(|| Ok(()))
    }
}

/// An operator metric a scan can report through [`MetricsInfo::set`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScanMetric {
    /// `operator.rows_scanned`: the rows the scan read.
    RowsScanned,
    /// `operator.row_groups_scanned`: the row groups the scan read.
    ///
    /// A row group is the unit a format lets the scan skip, e.g. a Parquet row
    /// group or an ORC stripe.
    RowGroupsScanned,
    /// `operator.total_row_groups_to_scan`: the row groups the scan read or skipped.
    ///
    /// Unlike the other metrics, this is the total found so far, not the amount
    /// since the last report.
    TotalRowGroupsToScan,
    /// `operator.bytes_scanned`: the bytes the scan read.
    BytesScanned,
}

impl ScanMetric {
    /// Return the name DuckDB's profiler uses for the metric, as accepted by `tracked_metrics`.
    pub fn name(self) -> &'static str {
        match self {
            ScanMetric::RowsScanned => "operator.rows_scanned",
            ScanMetric::RowGroupsScanned => "operator.row_groups_scanned",
            ScanMetric::TotalRowGroupsToScan => "operator.total_row_groups_to_scan",
            ScanMetric::BytesScanned => "operator.bytes_scanned",
        }
    }
}

/// Callback-scoped sink for the operator metrics of a scan.
#[derive(Debug)]
pub struct MetricsInfo<'a> {
    handle: &'a ffi::duckdb_v2_data_source_metrics_info_handle,
}

impl MetricsInfo<'_> {
    /// Report `value` for `metric`. DuckDB adds up what each collection reports,
    /// so pass the amount since the last report, except for [`ScanMetric::TotalRowGroupsToScan`].
    pub fn set(&self, metric: ScanMetric, value: u64) -> Result<()> {
        let name = metric.name();
        check_api_call!(
            ffi::duckdb_v2_data_source_metrics_set,
            *self.handle,
            name.as_ptr().cast(),
            name.len() as u64,
            value
        )
    }
}

/// What a downstream operator wants to know about the batch just produced.
#[derive(Debug)]
pub struct PartitionDataInfo<'a> {
    handle: &'a ffi::duckdb_v2_data_source_partition_data_info_handle,
}

impl PartitionDataInfo<'_> {
    /// Return whether a downstream operator needs this batch's ordering position.
    pub fn requires_batch_index(&self) -> Result<bool> {
        check_api_call!(
            ffi::duckdb_v2_data_source_partition_data_requires_batch_index,
            *self.handle,
            RET
        )
    }

    /// Return whether a downstream operator needs this batch's partitioning-column values.
    ///
    /// When true, call [`set_partition_value`](Self::set_partition_value) once
    /// for every index below [`count`](Self::count).
    pub fn requires_partition_columns(&self) -> Result<bool> {
        check_api_call!(
            ffi::duckdb_v2_data_source_partition_data_requires_partition_columns,
            *self.handle,
            RET
        )
    }

    /// Return the number of partitioning columns values are requested for.
    ///
    /// Zero when [`requires_partition_columns`](Self::requires_partition_columns) is false.
    pub fn count(&self) -> Result<usize> {
        check_api_call!(
            ffi::duckdb_v2_data_source_partition_data_get_partition_column_count,
            *self.handle,
            RET
        )
        .map(|column_count: ffi::idx_t| column_count as usize)
    }

    /// Map a requested partitioning column to its bind-declared column index.
    pub fn get_column_index(&self, partition_index: usize) -> Result<usize> {
        check_api_call!(
            ffi::duckdb_v2_data_source_partition_data_get_partition_column_index,
            *self.handle,
            partition_index as u64,
            RET
        )
        .map(|original_index: ffi::idx_t| original_index as usize)
    }

    /// Report the single value the batch carries for the partitioning column at `partition_index`.
    ///
    /// The value must have the declared type of the corresponding result
    /// column. Calling this again for the same index overwrites the previous
    /// value. Reported values only take effect together with a changed batch
    /// index, so [`DataSourcePartitionDataCallbacks::partition_data`] must return
    /// a new index whenever these values change.
    pub fn set_partition_value(&self, partition_index: usize, value: &Value) -> Result<()> {
        check_api_call!(
            ffi::duckdb_v2_data_source_partition_data_set_partition_value,
            *self.handle,
            partition_index as u64,
            value.handle
        )
    }
}

fn init_global_callback<T: DataSourceInitGlobalCallbacks>(
    context: &Context,
    info: ffi::duckdb_v2_data_source_init_global_info_handle,
) -> Result<()> {
    let user_data = get_callback_data!(&T, ffi::duckdb_v2_data_source_init_global_get_user_data, info)?;
    let bind_data = get_callback_data!(&T::BindData, ffi::duckdb_v2_data_source_init_global_get_bind_data, info)?;

    let global_state = T::init_global(user_data, context, bind_data, InitGlobalInfo { handle: &info })?;

    check_api_call!(
        ffi::duckdb_v2_data_source_init_global_set_global_state,
        info,
        &mut into_opaque(global_state)
    )
}

fn init_local_callback<T: DataSourceInitLocalCallbacks>(
    context: &Context,
    info: ffi::duckdb_v2_data_source_init_local_info_handle,
) -> Result<()> {
    let user_data = get_callback_data!(&T, ffi::duckdb_v2_data_source_init_local_get_user_data, info)?;
    let bind_data = get_callback_data!(&T::BindData, ffi::duckdb_v2_data_source_init_local_get_bind_data, info)?;
    let global_state = get_callback_data!(
        Option<&T::GlobalState>,
        ffi::duckdb_v2_data_source_init_local_get_global_state,
        info
    )?;

    let local_state = T::init_local(
        user_data,
        context,
        bind_data,
        global_state,
        InitLocalInfo { handle: &info },
    )?;

    check_api_call!(
        ffi::duckdb_v2_data_source_init_local_set_local_state,
        info,
        &mut into_opaque(local_state)
    )
}

fn exec_callback<T: DataSourceCallbacks>(
    context: &Context,
    info: ffi::duckdb_v2_data_source_exec_info_handle,
) -> Result<()> {
    let user_data = get_callback_data!(&T, ffi::duckdb_v2_data_source_exec_get_user_data, info)?;
    let bind_data = get_callback_data!(&T::BindData, ffi::duckdb_v2_data_source_exec_get_bind_data, info)?;
    let global_state = get_callback_data!(
        Option<&T::GlobalState>,
        ffi::duckdb_v2_data_source_exec_get_global_state,
        info
    )?;
    let local_state = get_callback_data!(
        Option<&mut T::LocalState>,
        ffi::duckdb_v2_data_source_exec_get_local_state,
        info
    )?;

    let mut output = DataChunk::borrowed(
        check_api_call!(ffi::duckdb_v2_data_source_exec_get_output_chunk, info, RET)?,
        true,
    )?;

    T::exec(
        user_data,
        context,
        bind_data,
        local_state,
        global_state,
        &mut output,
        ExecInfo { handle: &info },
    )
}

fn progress_callback<T: DataSourceProgressCallbacks>(
    context: &Context,
    info: ffi::duckdb_v2_data_source_progress_info_handle,
) -> Result<()> {
    let user_data = get_callback_data!(&T, ffi::duckdb_v2_data_source_progress_get_user_data, info)?;
    let bind_data = get_callback_data!(&T::BindData, ffi::duckdb_v2_data_source_progress_get_bind_data, info)?;
    let global_state = get_callback_data!(
        Option<&T::GlobalState>,
        ffi::duckdb_v2_data_source_progress_get_global_state,
        info
    )?;

    match T::progress(user_data, context, bind_data, global_state)? {
        Some(progress) => check_api_call!(ffi::duckdb_v2_data_source_progress_set_progress, info, progress),
        None => Ok(()),
    }
}

fn metrics_callback<T: DataSourceMetricsCallbacks>(
    context: &Context,
    info: ffi::duckdb_v2_data_source_metrics_info_handle,
) -> Result<()> {
    let user_data = get_callback_data!(&T, ffi::duckdb_v2_data_source_metrics_get_user_data, info)?;
    let bind_data = get_callback_data!(&T::BindData, ffi::duckdb_v2_data_source_metrics_get_bind_data, info)?;
    let global_state = get_callback_data!(
        Option<&T::GlobalState>,
        ffi::duckdb_v2_data_source_metrics_get_global_state,
        info
    )?;

    T::metrics(
        user_data,
        context,
        bind_data,
        global_state,
        MetricsInfo { handle: &info },
    )
}

fn partition_data_callback<T: DataSourcePartitionDataCallbacks>(
    context: &Context,
    info: ffi::duckdb_v2_data_source_partition_data_info_handle,
) -> Result<()> {
    let user_data = get_callback_data!(&T, ffi::duckdb_v2_data_source_partition_data_get_user_data, info)?;
    let bind_data = get_callback_data!(
        &T::BindData,
        ffi::duckdb_v2_data_source_partition_data_get_bind_data,
        info
    )?;
    let global_state = get_callback_data!(
        Option<&T::GlobalState>,
        ffi::duckdb_v2_data_source_partition_data_get_global_state,
        info
    )?;
    let local_state = get_callback_data!(
        Option<&mut T::LocalState>,
        ffi::duckdb_v2_data_source_partition_data_get_local_state,
        info
    )?;

    let batch_index = T::partition_data(
        user_data,
        context,
        bind_data,
        local_state,
        global_state,
        PartitionDataInfo { handle: &info },
    )?;

    // DuckDB validates the batch index on every call, whether or not a
    // downstream operator ends up using it.
    check_api_call!(
        ffi::duckdb_v2_data_source_partition_data_set_batch_index,
        info,
        batch_index as u64
    )
}

fn claim_batch_callback<T: DataSourceClaimBatchCallbacks>(
    context: &Context,
    info: ffi::duckdb_v2_data_source_claim_batch_info_handle,
) -> Result<()> {
    let user_data = get_callback_data!(&T, ffi::duckdb_v2_data_source_claim_batch_get_user_data, info)?;
    let bind_data = get_callback_data!(&T::BindData, ffi::duckdb_v2_data_source_claim_batch_get_bind_data, info)?;
    let local_state = get_callback_data!(
        Option<&mut T::LocalState>,
        ffi::duckdb_v2_data_source_claim_batch_get_local_state,
        info
    )?;
    let global_state = get_callback_data!(
        Option<&T::GlobalState>,
        ffi::duckdb_v2_data_source_claim_batch_get_global_state,
        info
    )?;

    let claimed = T::claim_batch(user_data, context, bind_data, local_state, global_state)?;

    check_api_call!(ffi::duckdb_v2_data_source_claim_batch_set_claimed, info, claimed)
}

/// Builds the data source a table function or `COPY FROM` scans with.
///
/// Optional callbacks are only registered through their `with_*` method,
/// so DuckDB falls back to its defaults for the others.
#[derive(Debug)]
pub struct DataSourceBuilder<T: DataSourceCallbacks> {
    user_data: OpaqueHandle<T>,
    init_global: ffi::duckdb_v2_data_source_init_global_callback_fn,
    init_local: ffi::duckdb_v2_data_source_init_local_callback_fn,
    progress: ffi::duckdb_v2_data_source_progress_callback_fn,
    metrics: ffi::duckdb_v2_data_source_metrics_callback_fn,
    partition_data: ffi::duckdb_v2_data_source_partition_data_callback_fn,
    claim_batch: ffi::duckdb_v2_data_source_claim_batch_callback_fn,
}

impl<T: DataSourceCallbacks> DataSourceBuilder<T> {
    /// Create a builder that scans with `implementation`.
    pub fn new(implementation: T) -> Self {
        Self {
            user_data: OpaqueHandle::new(implementation),
            init_global: None,
            init_local: None,
            progress: None,
            metrics: None,
            partition_data: None,
            claim_batch: None,
        }
    }

    pub(crate) fn build<F: HasFactory + ?Sized>(&self, link: &F) -> Result<DataSourceHandle> {
        let handle = DataSourceHandle::create(link)?;

        check_api_call!(
            ffi::duckdb_v2_data_source_set_user_data,
            handle.raw(),
            &mut self.user_data.to_handle()
        )?;

        register_callback! {
            T = DataSourceCallbacks,
            cb = ffi::duckdb_v2_data_source_set_exec_callback,
            handle = handle.raw(),
            args = (info: ffi::duckdb_v2_data_source_exec_info_handle),
            exec = exec_callback,
        }?;

        if self.init_global.is_some() {
            check_api_call!(
                ffi::duckdb_v2_data_source_set_init_global_callback,
                handle.raw(),
                self.init_global
            )?;
        }
        if self.init_local.is_some() {
            check_api_call!(
                ffi::duckdb_v2_data_source_set_init_local_callback,
                handle.raw(),
                self.init_local
            )?;
        }
        // Once a progress callback is set, DuckDB no longer treats the progress as unknown.
        if self.progress.is_some() {
            check_api_call!(
                ffi::duckdb_v2_data_source_set_progress_callback,
                handle.raw(),
                self.progress
            )?;
        }
        if self.metrics.is_some() {
            check_api_call!(
                ffi::duckdb_v2_data_source_set_metrics_callback,
                handle.raw(),
                self.metrics
            )?;
        }
        if self.partition_data.is_some() {
            check_api_call!(
                ffi::duckdb_v2_data_source_set_partition_data_callback,
                handle.raw(),
                self.partition_data
            )?;
        }
        if self.claim_batch.is_some() {
            check_api_call!(
                ffi::duckdb_v2_data_source_set_claim_batch_callback,
                handle.raw(),
                self.claim_batch
            )?;
        }

        Ok(handle)
    }
}

impl<T: DataSourceInitGlobalCallbacks> DataSourceBuilder<T> {
    /// Create the shared state and thread count through [`DataSourceInitGlobalCallbacks`].
    ///
    /// Without this the global state is `None` and the scan runs on one thread.
    pub fn with_init_global(mut self) -> Self {
        self.init_global = callback_trampoline! {
            T = DataSourceInitGlobalCallbacks,
            args = (info: ffi::duckdb_v2_data_source_init_global_info_handle),
            exec = init_global_callback,
        };
        self
    }
}

impl<T: DataSourceInitLocalCallbacks> DataSourceBuilder<T> {
    /// Create the state of each scanning thread through [`DataSourceInitLocalCallbacks`].
    ///
    /// Without this the local state is `None`.
    pub fn with_init_local(mut self) -> Self {
        self.init_local = callback_trampoline! {
            T = DataSourceInitLocalCallbacks,
            args = (info: ffi::duckdb_v2_data_source_init_local_info_handle),
            exec = init_local_callback,
        };
        self
    }
}

impl<T: DataSourceProgressCallbacks> DataSourceBuilder<T> {
    /// Report scan progress through [`DataSourceProgressCallbacks`].
    ///
    /// Without this DuckDB treats the scan's progress as unknown.
    pub fn with_progress(mut self) -> Self {
        self.progress = callback_trampoline! {
            T = DataSourceProgressCallbacks,
            args = (info: ffi::duckdb_v2_data_source_progress_info_handle),
            exec = progress_callback,
        };
        self
    }
}

impl<T: DataSourceMetricsCallbacks> DataSourceBuilder<T> {
    /// Report scan metrics to the profiler through [`DataSourceMetricsCallbacks`].
    pub fn with_metrics(mut self) -> Self {
        self.metrics = callback_trampoline! {
            T = DataSourceMetricsCallbacks,
            args = (info: ffi::duckdb_v2_data_source_metrics_info_handle),
            exec = metrics_callback,
        };
        self
    }
}

impl<T: DataSourcePartitionDataCallbacks> DataSourceBuilder<T> {
    /// Describe produced batches through [`DataSourcePartitionDataCallbacks`].
    ///
    /// Batch indices let an insertion-order preserving query scan in parallel.
    pub fn with_partition_data(mut self) -> Self {
        self.partition_data = callback_trampoline! {
            T = DataSourcePartitionDataCallbacks,
            args = (info: ffi::duckdb_v2_data_source_partition_data_info_handle),
            exec = partition_data_callback,
        };
        self
    }
}

impl<T: DataSourceClaimBatchCallbacks> DataSourceBuilder<T> {
    /// Scan in batches claimed through [`DataSourceClaimBatchCallbacks`].
    pub fn with_claim_batch(mut self) -> Self {
        self.claim_batch = callback_trampoline! {
            T = DataSourceClaimBatchCallbacks,
            args = (info: ffi::duckdb_v2_data_source_claim_batch_info_handle),
            exec = claim_batch_callback,
        };
        self
    }
}

/// Produces the rows of a scan.
///
/// The bind data is set by the function that scans the data source. The
/// states are `None` unless [`DataSourceInitGlobalCallbacks`] and
/// [`DataSourceInitLocalCallbacks`] are enabled; use `()` when they are not.
pub trait DataSourceCallbacks: Send + Sync + 'static {
    /// Data set by the bind callback of the scanning function.
    type BindData: Any + Send + Sync;
    /// State shared by all threads scanning one function call.
    type GlobalState: Any + Send + Sync;
    /// Mutable state local to one scanning thread.
    type LocalState: Any + Send;

    /// **Exec:** write the next batch of rows to `output`, leaving it empty when the scan is done.
    /// [`ExecInfo`] maps the output columns and can declare a different outcome.
    fn exec(
        &self,
        context: &Context,
        bind_data: &Self::BindData,
        local_state: Option<&mut Self::LocalState>,
        global_state: Option<&Self::GlobalState>,
        output: &mut DataChunk<'_>,
        exec_info: ExecInfo<'_>,
    ) -> Result<()>;
}

/// Creates the state all threads of a scan share.
///
/// Runs once per scan, before any other scan callback. Enable it with
/// [`DataSourceBuilder::with_init_global`].
pub trait DataSourceInitGlobalCallbacks: DataSourceCallbacks {
    /// **Initialize global:** create the shared state; [`InitGlobalInfo`] can allow more threads.
    fn init_global(
        &self,
        context: &Context,
        bind_data: &Self::BindData,
        info: InitGlobalInfo<'_>,
    ) -> Result<Self::GlobalState>;
}

/// Creates the state of one scanning thread.
///
/// Runs once on every thread that scans, typically to claim its share of the
/// work from the global state. Enable it with [`DataSourceBuilder::with_init_local`].
pub trait DataSourceInitLocalCallbacks: DataSourceCallbacks {
    /// **Initialize local:** create the state of the calling thread.
    fn init_local(
        &self,
        context: &Context,
        bind_data: &Self::BindData,
        global_state: Option<&Self::GlobalState>,
        info: InitLocalInfo<'_>,
    ) -> Result<Self::LocalState>;
}

/// Reports how far a scan has advanced.
///
/// DuckDB calls it on demand while other threads scan, so read the global
/// state thread-safely. Enable it with [`DataSourceBuilder::with_progress`].
pub trait DataSourceProgressCallbacks: DataSourceCallbacks {
    /// **Progress:** report execution progress from `0.0` to `1.0`; `None` reports none.
    fn progress(
        &self,
        context: &Context,
        bind_data: &Self::BindData,
        global_state: Option<&Self::GlobalState>,
    ) -> Result<Option<f64>>;
}

/// Reports what a scan did to DuckDB's profiler.
///
/// Enable the callback with [`DataSourceBuilder::with_metrics`]. DuckDB calls
/// it when it collects the scan's metrics, e.g. with profiling enabled: once
/// from every thread that scanned, as that thread finishes. It can therefore run
/// while other threads still scan or report, so keep the counters in the global
/// state in atomics and read them with an exchange, so that each amount is
/// reported once.
pub trait DataSourceMetricsCallbacks: DataSourceCallbacks {
    /// **Metrics:** report the scan's metrics through `metrics`.
    /// `global_state` is `None` when the scan was never initialized or set no state.
    fn metrics(
        &self,
        context: &Context,
        bind_data: &Self::BindData,
        global_state: Option<&Self::GlobalState>,
        metrics: MetricsInfo<'_>,
    ) -> Result<()>;
}

/// Describes the batches a scan produces to DuckDB.
///
/// Implement this for scans that can report where the batch they just produced
/// sits in the scan's order, and optionally the single value their partitions
/// carry for some columns. Enable it with [`DataSourceBuilder::with_partition_data`],
/// which table functions with
/// [`TablePartitioningCallbacks`](crate::table_function::TablePartitioningCallbacks) do themselves.
///
/// Reporting batch indices makes DuckDB order the scan's output by them instead
/// of by the order batches arrive in, which is what lets an insertion-order
/// preserving query stay parallel.
pub trait DataSourcePartitionDataCallbacks: DataSourceCallbacks {
    /// **Partition data:** describe the batch [`exec`](DataSourceCallbacks::exec) just produced.
    ///
    /// Runs on the worker thread that produced the batch, and only when a
    /// downstream operator needs the batch's ordering position, the values of a
    /// set of partitioning columns, or both; [`PartitionDataInfo`] reports which of
    /// those were requested and receives the column values.
    ///
    /// The returned batch index is the batch's ordering position. It must not
    /// decrease across successive calls on the same thread, must be unique
    /// across threads for the ordering to be meaningful, must stay below
    /// roughly `10^13`, and must change whenever the reported partitioning
    /// column values change. It is reported on every call, since DuckDB
    /// validates it even when nothing consumes it.
    fn partition_data(
        &self,
        context: &Context,
        bind_data: &Self::BindData,
        local_state: Option<&mut Self::LocalState>,
        global_state: Option<&Self::GlobalState>,
        partition_data: PartitionDataInfo<'_>,
    ) -> Result<usize>;
}

/// Distributes scan work across threads in batches.
///
/// Each scanning thread claims a batch into its local state before its first
/// [`exec`](DataSourceCallbacks::exec) call and whenever `exec` returns an empty
/// output chunk. Each `exec` call produces rows only from the current batch.
/// Returning `false` from `claim_batch` ends the scan for that thread.
///
/// Batch boundaries let multi-file functions preserve per-file row order across
/// threads. Enable it with [`DataSourceBuilder::with_claim_batch`].
pub trait DataSourceClaimBatchCallbacks: DataSourceCallbacks {
    /// **Claim batch:** reserve the next batch in `local_state`, returning `false` if none remain.
    /// Other threads may block on this callback; reserve the work here and read it in `exec`.
    fn claim_batch(
        &self,
        context: &Context,
        bind_data: &Self::BindData,
        local_state: Option<&mut Self::LocalState>,
        global_state: Option<&Self::GlobalState>,
    ) -> Result<bool>;
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
