//! User-defined table functions.
//!
//! Implement [`TableFunctionCallbacks`] to bind arguments and declare output
//! columns, and scan with a [`DataSourceBuilder`] that produces the rows.
//! [`TableFunctionBuilder`] registers both and configures projection pushdown.
//! Functions that can apply the query's filters themselves implement
//! [`TableFilterPushdownCallbacks`], functions whose batches carry a single
//! value for some columns implement [`TablePartitioningCallbacks`], and
//! functions that know their columns' statistics implement [`TableStatsCallbacks`].
//! Readers wrapped by a [`MultiFileFunctionBuilder`](crate::multi_file::MultiFileFunctionBuilder)
//! can also implement [`TableGetBindInfoCallbacks`].

use std::any::Any;

use crate::ffi;

use crate::stats::Stats;
use crate::{
    Result,
    bind_arguments::BindArguments,
    builder_helpers::{
        OpaqueHandle, callback_trampoline, ffi_enum_redeclaration, get_callback_data, into_opaque, register_callback,
    },
    check_api_call,
    connection::{Context, FFILink},
    data_source::{DataSourceBuilder, DataSourceCallbacks, DataSourcePartitionDataCallbacks},
    expression::Expression,
    handles::{TableFunctionBuilderHandle, TableFunctionBuilderLink},
    logical_type::LogicalType,
    raw::{FromRaw, RawExt},
    signature::SignatureBuilder,
    value::Value,
};

ffi_enum_redeclaration! {
    pub enum OrderPreservation <- ffi::DUCKDB_V2_ORDER_PRESERVATION {
        None = DUCKDB_V2_ORDER_PRESERVATION_NO_ORDER,
        Insertion = DUCKDB_V2_ORDER_PRESERVATION_INSERTION_ORDER,
        Fixes = DUCKDB_V2_ORDER_PRESERVATION_FIXED_ORDER
    }
}
/// Callback-scoped output-schema builder.
#[derive(Debug)]
pub struct BindFunctionHandle<'a>(&'a ffi::duckdb_v2_table_function_bind_info_handle);

impl<'a> BindFunctionHandle<'a> {
    /// Append a result column in declaration order.
    pub fn add_result_column(&self, name: &str, logical_type: &LogicalType) -> Result<()> {
        check_api_call!(
            ffi::duckdb_v2_table_function_bind_add_result_column,
            *self.0,
            name.as_ptr().cast(),
            name.len() as u64,
            logical_type.raw()
        )
    }

    /// Hint the output row count to the optimizer; a different actual count is not an error.
    /// Setting `is_exact` also makes the estimate an upper bound.
    pub fn set_cardinality(&self, cardinality: usize, is_exact: bool) -> Result<()> {
        check_api_call!(
            ffi::duckdb_v2_table_function_bind_set_cardinality,
            *self.0,
            cardinality as u64,
            is_exact
        )
    }

    /// Set output ordering; defaults to [`OrderPreservation::Insertion`].
    /// [`OrderPreservation::None`] allows parallel output without a partition-data callback.
    pub fn set_order(&self, order: OrderPreservation) -> Result<()> {
        check_api_call!(
            ffi::duckdb_v2_table_function_bind_set_order_preservation,
            *self.0,
            order.into()
        )
    }
}

fn bind_callback<T: TableFunctionCallbacks>(
    context: &Context,
    info: ffi::duckdb_v2_function_bind_info_handle,
    result: ffi::duckdb_v2_table_function_bind_info_handle,
) -> Result<()> {
    let user_data = get_callback_data!(&T, ffi::duckdb_v2_function_bind_get_user_data, info)?;

    let arguments = BindArguments::new(&info);

    let bind_data = T::bind(user_data, context, arguments, BindFunctionHandle(&result))?;

    check_api_call!(
        ffi::duckdb_v2_function_bind_set_bind_data,
        info,
        &mut into_opaque(bind_data)
    )
}

/// Candidate filters and column mappings offered for pushdown.
#[derive(Debug)]
pub struct PushdownData<'a> {
    handle: &'a ffi::duckdb_v2_table_function_filter_pushdown_info_handle,
}

impl<'a> PushdownData<'a> {
    /// Return the number of columns in the pushdown-time column list.
    pub fn count(&self) -> Result<usize> {
        check_api_call!(
            ffi::duckdb_v2_table_function_filter_pushdown_get_column_count,
            *self.handle,
            RET
        )
        .map(|column_count| column_count as usize)
    }

    /// Map a pushdown-time position to its bind-declared column index.
    pub fn get_column_index(&self, projected_index: usize) -> Result<usize> {
        check_api_call!(
            ffi::duckdb_v2_table_function_filter_pushdown_get_column_index,
            *self.handle,
            projected_index as u64,
            RET
        )
        .map(|original_index| original_index as usize)
    }

    /// Return the number of filter predicates offered for pushdown, combined with `AND`.
    pub fn filter_count(&self) -> Result<usize> {
        check_api_call!(
            ffi::duckdb_v2_table_function_filter_pushdown_get_filter_count,
            *self.handle,
            RET
        )
        .map(|value| value as usize)
    }

    /// Borrow the bound boolean filter expression at `index` for the duration of the callback.
    pub fn filter(&self, index: usize) -> Result<Expression<'a>> {
        check_api_call!(
            ffi::duckdb_v2_table_function_filter_pushdown_get_filter,
            *self.handle,
            index as u64,
            RET
        )
        .map(|expression_handle| Expression {
            handle: expression_handle,
            _marker: std::marker::PhantomData,
        })
    }

    /// Accept responsibility for applying the filter at `index` in the table function.
    ///
    /// DuckDB stops applying accepted filters, so every emitted row must satisfy
    /// them. Unaccepted filters remain enforced by DuckDB.
    pub fn accept_pushdown(&self, index: usize) -> Result<()> {
        check_api_call!(
            ffi::duckdb_v2_table_function_filter_pushdown_accept,
            *self.handle,
            index as u64
        )
    }
}

fn filter_pushdown_callback<T: TableFilterPushdownCallbacks>(
    context: &Context,
    info: ffi::duckdb_v2_table_function_filter_pushdown_info_handle,
) -> Result<()> {
    let user_data = get_callback_data!(&T, ffi::duckdb_v2_table_function_filter_pushdown_get_user_data, info)?;
    let bind_data = get_callback_data!(
        &T::BindData,
        ffi::duckdb_v2_table_function_filter_pushdown_get_bind_data,
        info
    )?;

    T::pushdown_filter(user_data, context, bind_data, PushdownData { handle: &info })
}

fn get_bind_info_callback<T: TableGetBindInfoCallbacks>(
    context: &Context,
    info: ffi::duckdb_v2_table_function_get_bind_info_info_handle,
) -> Result<()> {
    let user_data = get_callback_data!(&T, ffi::duckdb_v2_table_function_get_bind_info_get_user_data, info)?;
    let bind_data = get_callback_data!(
        &T::BindData,
        ffi::duckdb_v2_table_function_get_bind_info_get_bind_data,
        info
    )?;

    T::bind_info(user_data, context, bind_data, BindInfoApi { handle: &info })
}

fn stats_callback<T: TableStatsCallbacks>(
    context: &Context,
    info: ffi::duckdb_v2_table_function_stats_info_handle,
) -> Result<()> {
    let user_data = get_callback_data!(&T, ffi::duckdb_v2_table_function_stats_get_user_data, info)?;
    let bind_data = get_callback_data!(&T::BindData, ffi::duckdb_v2_table_function_stats_get_bind_data, info)?;

    let stats = check_api_call!(ffi::duckdb_v2_table_function_stats_get_result_stats, info, RET)
        // SAFETY: DuckDB keeps the result statistics alive until this callback returns.
        .map(|handle| unsafe { Stats::from_raw(handle) })?;

    let column_index =
        check_api_call!(ffi::duckdb_v2_table_function_stats_get_column_index, info, RET).map(|x| x as usize)?;

    T::stats(user_data, context, bind_data, &stats, column_index)
}

ffi_enum_redeclaration! {
    /// Whether, and how, a scan's partitions line up with a set of columns.
    ///
    /// Reported by [`TablePartitioningCallbacks::partitioning`].
    pub enum TablePartitionInfo <- ffi::DUCKDB_V2_TABLE_PARTITION_INFO {
        /// The scan is not known to be partitioned by the requested columns.
        NotPartitioned = DUCKDB_V2_TABLE_PARTITION_INFO_NOT_PARTITIONED,
        /// Each produced partition carries exactly one distinct value for the requested columns.
        ///
        /// The only variant that unlocks the partitioned aggregate optimization.
        SingleValuePartitions = DUCKDB_V2_TABLE_PARTITION_INFO_SINGLE_VALUE_PARTITIONS,
        /// The produced partitions overlap only at their boundaries.
        OverlappingPartitions = DUCKDB_V2_TABLE_PARTITION_INFO_OVERLAPPING_PARTITIONS,
        /// The produced partitions are disjoint ranges.
        DisjointPartitions = DUCKDB_V2_TABLE_PARTITION_INFO_DISJOINT_PARTITIONS,
    }
}

/// The candidate `GROUP BY` column set the optimizer is asking about.
#[derive(Debug)]
pub struct PartitioningData<'a> {
    handle: &'a ffi::duckdb_v2_table_function_partitioning_info_handle,
}

impl<'a> PartitioningData<'a> {
    /// Return the number of columns in the candidate column set.
    pub fn count(&self) -> Result<usize> {
        check_api_call!(
            ffi::duckdb_v2_table_function_partitioning_get_partition_column_count,
            *self.handle,
            RET
        )
        .map(|column_count| column_count as usize)
    }

    /// Map a candidate column to its bind-declared column index.
    pub fn get_column_index(&self, partition_index: usize) -> Result<usize> {
        check_api_call!(
            ffi::duckdb_v2_table_function_partitioning_get_partition_column_index,
            *self.handle,
            partition_index as u64,
            RET
        )
        .map(|original_index| original_index as usize)
    }
}

fn partitioning_callback<T: TablePartitioningCallbacks>(
    context: &Context,
    info: ffi::duckdb_v2_table_function_partitioning_info_handle,
) -> Result<()> {
    let user_data = get_callback_data!(&T, ffi::duckdb_v2_table_function_partitioning_get_user_data, info)?;
    let bind_data = get_callback_data!(
        &T::BindData,
        ffi::duckdb_v2_table_function_partitioning_get_bind_data,
        info
    )?;

    let partition_info = T::partitioning(user_data, context, bind_data, PartitioningData { handle: &info })?;

    check_api_call!(
        ffi::duckdb_v2_table_function_partitioning_set_partition_info,
        info,
        partition_info.into()
    )
}

/// Builds and registers a user-defined table function.
#[derive(Debug)]
pub struct TableFunctionBuilder<T: TableFunctionCallbacks, S: DataSourceCallbacks<BindData = T::BindData>> {
    name: String,
    signature: SignatureBuilder,
    user_data: OpaqueHandle<T>,
    data_source: DataSourceBuilder<S>,
    projection_pushdown: bool,
    filter_pushdown_callback: ffi::duckdb_v2_table_function_filter_pushdown_callback_fn,
    partitioning_callback: ffi::duckdb_v2_table_function_partitioning_callback_fn,
    stats_callback: ffi::duckdb_v2_table_function_stats_callback_fn,
    get_bind_info_callback: ffi::duckdb_v2_table_function_get_bind_info_callback_fn,
}

impl<T: TableFilterPushdownCallbacks, S: DataSourceCallbacks<BindData = T::BindData>> TableFunctionBuilder<T, S> {
    /// Claim filters in the scan, enabling [`TableFilterPushdownCallbacks`].
    ///
    /// Without this DuckDB never offers the function its filters and applies
    /// all of them itself.
    pub fn with_filter_pushdown(mut self) -> Self {
        self.filter_pushdown_callback = callback_trampoline! {
            T = TableFilterPushdownCallbacks,
            args = (info: ffi::duckdb_v2_table_function_filter_pushdown_info_handle),
            exec = filter_pushdown_callback,
        };
        self
    }
}

impl<T: TableGetBindInfoCallbacks, S: DataSourceCallbacks<BindData = T::BindData>> TableFunctionBuilder<T, S> {
    /// Enable column identifiers and reader metadata through [`TableGetBindInfoCallbacks`].
    /// Without this callback, multi-file readers match columns by name only.
    pub fn with_get_bind_info(mut self) -> Self {
        self.get_bind_info_callback = callback_trampoline! {
            T = TableGetBindInfoCallbacks,
            args = (info: ffi::duckdb_v2_table_function_get_bind_info_info_handle),
            exec = get_bind_info_callback,
        };
        self
    }
}

impl<T: TablePartitioningCallbacks, S: DataSourcePartitionDataCallbacks<BindData = T::BindData>>
    TableFunctionBuilder<T, S>
{
    /// Report partitioning through [`TablePartitioningCallbacks`].
    ///
    /// DuckDB requires partition data along with partitioning, so this also
    /// enables [`DataSourceBuilder::with_partition_data`].
    pub fn with_partitioning(mut self) -> Self {
        self.data_source = self.data_source.with_partition_data();
        self.partitioning_callback = callback_trampoline! {
            T = TablePartitioningCallbacks,
            args = (info: ffi::duckdb_v2_table_function_partitioning_info_handle),
            exec = partitioning_callback,
        };
        self
    }
}

impl<T: TableStatsCallbacks, S: DataSourceCallbacks<BindData = T::BindData>> TableFunctionBuilder<T, S> {
    /// Enable [`TableStatsCallbacks::stats`] during query optimization.
    pub fn with_stats(mut self) -> Self {
        self.stats_callback = callback_trampoline! {
            T = TableStatsCallbacks,
            args = (info: ffi::duckdb_v2_table_function_stats_info_handle),
            exec = stats_callback,
        };
        self
    }
}

impl<T: TableFunctionCallbacks, S: DataSourceCallbacks<BindData = T::BindData>> TableFunctionBuilder<T, S> {
    /// Create a builder from a name, signature, bind implementation, and the data source it scans with.
    pub fn new(name: &str, signature: SignatureBuilder, implementation: T, data_source: DataSourceBuilder<S>) -> Self {
        TableFunctionBuilder {
            name: name.to_string(),
            signature,
            user_data: OpaqueHandle::new(implementation),
            data_source,
            projection_pushdown: false,
            filter_pushdown_callback: None,
            partitioning_callback: None,
            stats_callback: None,
            get_bind_info_callback: None,
        }
    }

    /// Enable or disable projection pushdown.
    ///
    /// When enabled, the data source's column info reports only requested
    /// columns and maps them back to the bind-declared schema. Execution output
    /// contains those projected columns in the reported order.
    pub fn with_projection_pushdown(mut self, projection_pushdown: bool) -> Self {
        self.projection_pushdown = projection_pushdown;
        self
    }

    fn build(&mut self, handle: &TableFunctionBuilderHandle, link: &dyn FFILink) -> Result<()> {
        check_api_call!(
            ffi::duckdb_v2_table_function_set_name,
            handle.raw(),
            self.name.as_ptr().cast(),
            self.name.len() as u64
        )?;

        let signature = check_api_call!(ffi::duckdb_v2_table_function_get_signature, handle.raw(), RET)?;

        let docs = check_api_call!(ffi::duckdb_v2_table_function_get_docs, handle.raw(), RET)?;

        std::mem::take(&mut self.signature).build(link, &signature, &docs)?;

        check_api_call!(
            ffi::duckdb_v2_table_function_set_projection_pushdown,
            handle.raw(),
            self.projection_pushdown
        )?;

        check_api_call!(
            ffi::duckdb_v2_table_function_set_user_data,
            handle.raw(),
            &mut self.user_data.to_handle()
        )?;

        let data_source = self.data_source.build(link)?;
        check_api_call!(
            ffi::duckdb_v2_table_function_set_data_source,
            handle.raw(),
            data_source.raw()
        )?;

        // Only registered through `with_filter_pushdown`, so that DuckDB does
        // not ask a function that cannot claim any filter.
        if self.filter_pushdown_callback.is_some() {
            check_api_call!(
                ffi::duckdb_v2_table_function_set_filter_pushdown_callback,
                handle.raw(),
                self.filter_pushdown_callback
            )?;
        }

        if self.partitioning_callback.is_some() {
            check_api_call!(
                ffi::duckdb_v2_table_function_set_partitioning_callback,
                handle.raw(),
                self.partitioning_callback
            )?;
        }

        if self.get_bind_info_callback.is_some() {
            check_api_call!(
                ffi::duckdb_v2_table_function_set_get_bind_info_callback,
                handle.raw(),
                self.get_bind_info_callback
            )?;
        }

        if self.stats_callback.is_some() {
            check_api_call!(
                ffi::duckdb_v2_table_function_set_stats_callback,
                handle.raw(),
                self.stats_callback
            )?;
        }

        register_callback! {
            T = TableFunctionCallbacks,
            cb = ffi::duckdb_v2_table_function_set_bind_callback,
            handle = handle.raw(),
            args = (
                info: ffi::duckdb_v2_function_bind_info_handle,
                result: ffi::duckdb_v2_table_function_bind_info_handle,
            ),
            exec = bind_callback,
        }
    }

    /// Register through a connection, consuming the builder.
    #[allow(private_bounds)]
    pub fn register<C: TableFunctionBuilderLink + FFILink>(mut self, link: &C) -> Result<()> {
        let handle = link.create_table_function_handle()?;
        self.build(&handle, link)?;

        link.register_table_function_handle(handle)
    }
}

/// Binds a table function call: validates its arguments and declares its columns.
///
/// The rows come from the [`DataSourceBuilder`] passed to [`TableFunctionBuilder::new`],
/// whose callbacks read the bind data created here.
pub trait TableFunctionCallbacks: Send + Sync + 'static {
    /// Data shared from binding through optimization and execution.
    type BindData: Any + Send + Sync;

    /// **Bind:** validate arguments, declare columns, and create shared data.
    fn bind(
        &self,
        context: &Context,
        arguments: BindArguments<'_>,
        bind_handle: BindFunctionHandle<'_>,
    ) -> Result<Self::BindData>;
}

/// Applies query filters inside a table function.
///
/// Implement this for table functions that can evaluate some of the query's
/// filters while scanning, for instance by skipping files, row groups, or rows
/// that cannot match. Enable the callback with
/// [`TableFunctionBuilder::with_filter_pushdown`]; it is ignored, and never
/// registered, without it.
pub trait TableFilterPushdownCallbacks: TableFunctionCallbacks {
    /// Claim filters with [`PushdownData::accept_pushdown`]; every emitted row must satisfy them.
    /// Recording accepted filters in shared `BindData` requires interior mutability.
    fn pushdown_filter(
        &self,
        context: &Context,
        bind_data: &Self::BindData,
        pushdown_data: PushdownData<'_>,
    ) -> Result<()>;
}

/// Reports that a table function's batches carry a single value for some columns.
///
/// Claiming single-value partitions lets the optimizer replace a hash aggregate
/// with a partitioned one. The batches are described by the data source's
/// [`DataSourcePartitionDataCallbacks`], so both are enabled together with
/// [`TableFunctionBuilder::with_partitioning`].
pub trait TablePartitioningCallbacks: TableFunctionCallbacks {
    /// **Partitioning:** report how the scan partitions a candidate `GROUP BY` column set.
    ///
    /// Runs on the planning thread, once per candidate column set, and must be
    /// deterministic for a given set because the optimizer may discard the plan
    /// it was called for. Only [`TablePartitionInfo::SingleValuePartitions`]
    /// unlocks the partitioned aggregate optimization; every other variant
    /// keeps the regular hash aggregate.
    ///
    /// Claiming single-value partitions commits
    /// [`partition_data`](DataSourcePartitionDataCallbacks::partition_data) to
    /// reporting the values of those columns for every batch.
    fn partitioning(
        &self,
        context: &Context,
        bind_data: &Self::BindData,
        partitioning_data: PartitioningData<'_>,
    ) -> Result<TablePartitionInfo>;
}

/// Callback-scoped access to column identifiers and reader metadata.
#[derive(Debug)]
pub struct BindInfoApi<'a> {
    handle: &'a ffi::duckdb_v2_table_function_get_bind_info_info_handle,
}

impl<'a> BindInfoApi<'a> {
    /// Assign an `INTEGER` field ID or `VARCHAR` name to a result column or nested field.
    ///
    /// `child_indexes` identifies the nested field: a `STRUCT` field index or `0`
    /// for `LIST` elements at each level. An empty path identifies the column itself.
    pub fn set_column_identifier(&self, col_index: usize, child_indexes: &[u64], identifier: &Value) -> Result<()> {
        check_api_call!(
            ffi::duckdb_v2_table_function_get_bind_info_set_column_identifier,
            *self.handle,
            col_index as u64,
            child_indexes.as_ptr(),
            child_indexes.len() as u64,
            identifier.raw()
        )
    }

    /// Set a reader metadata option, replacing any existing value for the key.
    /// Multi-file functions expose these options as per-file reader metadata.
    pub fn set_option(&self, key: impl AsRef<str>, value: &Value) -> Result<()> {
        let str = key.as_ref();
        check_api_call!(
            ffi::duckdb_v2_table_function_get_bind_info_set_option,
            *self.handle,
            str.as_ptr().cast(),
            str.len() as u64,
            value.raw()
        )
    }
}

/// Reports column identifiers and reader metadata for a bound table function.
///
/// Implement this for single-file readers wrapped by a
/// [`MultiFileFunctionBuilder`](crate::multi_file::MultiFileFunctionBuilder).
/// The wrapper requests this information for each file it binds, matches columns
/// by the reported identifiers (so field IDs can identify renamed columns), and
/// exposes the options as per-file reader metadata. The callback is only registered
/// when [`TableFunctionBuilder::with_get_bind_info`] is called.
pub trait TableGetBindInfoCallbacks: TableFunctionCallbacks {
    /// **Bind info:** report column identifiers and reader metadata for `bind_data` through `api`.
    /// May run multiple times per bind; report only information established by [`bind`](TableFunctionCallbacks::bind).
    fn bind_info(&self, context: &Context, bind_data: &Self::BindData, api: BindInfoApi<'_>) -> Result<()>;
}

/// Narrows the statistics of a table function's columns during query optimization.
///
/// Enable the callback with [`TableFunctionBuilder::with_stats`]; it is ignored,
/// and never registered, without it. DuckDB calls it for each declared column the
/// query reads, possibly more than once per column.
///
/// The column statistics start out unknown. Narrowing them is a guarantee DuckDB
/// uses to simplify the query: output that breaks it produces wrong query results.
pub trait TableStatsCallbacks: TableFunctionCallbacks {
    /// **Stats:** narrow `stats` for the declared column at `column_index`, in declaration order.
    fn stats(
        &self,
        context: &Context,
        bind_data: &Self::BindData,
        stats: &Stats<'_>,
        column_index: usize,
    ) -> Result<()>;
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
