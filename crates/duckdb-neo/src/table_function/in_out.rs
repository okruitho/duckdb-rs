use crate::{
    Result,
    builder_helpers::ffi_enum_redeclaration,
    check_api_call,
    connection::FFILink,
    enums::TableFunctionProperty,
    ffi,
    handles::{TableFunctionBuilderHandle, TableFunctionBuilderLink},
    operator::{OperatorBuilder, OperatorCallbacks},
    raw::RawExt,
    signature::SignatureBuilder,
};

use super::{
    TableFunctionCallbacks, TableFunctionCommon, TableStatsCallbacks, TableToStringCallbacks, stats_trampoline,
    to_string_trampoline,
};

ffi_enum_redeclaration! {
    /// Where the input chunks of an [`OperatorTableFunctionBuilder`]'s operator come from.
    ///
    /// [`BindFunctionHandle::input_column_count`](super::BindFunctionHandle::input_column_count)
    /// and its siblings describe the input columns during bind.
    pub enum TableOperatorInput <- ffi::DUCKDB_V2_TABLE_OPERATOR_INPUT {
        /// The positional arguments, one input row per set of them.
        ///
        /// Constant arguments, e.g. `f(1)`, are a single input row. Arguments that reference a
        /// preceding table, e.g. `FROM t, f(t.x)`, are one row per row of `t`, and every produced
        /// row is joined to the row it was produced for. The operator cannot finalize.
        Arguments = DUCKDB_V2_TABLE_OPERATOR_INPUT_ARGUMENTS,
        /// A table passed as a subquery, e.g. `f((SELECT * FROM t))`, possibly on several threads.
        ///
        /// The table is the only positional argument, so the signature may only declare named parameters.
        /// Such a function cannot be overloaded, and cannot finalize when the table is correlated with an outer query.
        Table = DUCKDB_V2_TABLE_OPERATOR_INPUT_TABLE,
    }
}

/// Builds and registers a table in-out function, whose rows an operator produces from an input.
///
/// Unlike a [`TableFunctionBuilder`](super::TableFunctionBuilder), it transforms its
/// [`TableOperatorInput`] instead of scanning a data source, so the scan-only features are missing:
/// filter and projection pushdown, partitioning and virtual columns.
#[derive(Debug)]
pub struct OperatorTableFunctionBuilder<T: TableFunctionCallbacks, O: OperatorCallbacks<BindData = T::BindData>> {
    common: TableFunctionCommon<T>,
    operator: OperatorBuilder<O>,
    input: TableOperatorInput,
}

impl<T: TableToStringCallbacks, O: OperatorCallbacks<BindData = T::BindData>> OperatorTableFunctionBuilder<T, O> {
    /// Describe the function in query plans through [`TableToStringCallbacks`].
    pub fn with_to_string(mut self) -> Self {
        self.common.to_string_callback = to_string_trampoline::<T>();
        self
    }
}

impl<T: TableStatsCallbacks, O: OperatorCallbacks<BindData = T::BindData>> OperatorTableFunctionBuilder<T, O> {
    /// Enable [`TableStatsCallbacks::stats`] during query optimization.
    pub fn with_stats(mut self) -> Self {
        self.common.stats_callback = stats_trampoline::<T>();
        self
    }
}

impl<T: TableFunctionCallbacks, O: OperatorCallbacks<BindData = T::BindData>> OperatorTableFunctionBuilder<T, O> {
    /// Create a builder from a name, signature, bind implementation, and the operator producing the rows from `input`.
    pub fn new(
        name: &str,
        signature: SignatureBuilder,
        implementation: T,
        operator: OperatorBuilder<O>,
        input: TableOperatorInput,
    ) -> Self {
        Self {
            common: TableFunctionCommon::new(name, signature, implementation),
            operator,
            input,
        }
    }

    /// Set a DuckDB function property.
    pub fn set_property(mut self, item: TableFunctionProperty) -> Self {
        self.common.set_property(item);
        self
    }

    fn build(&mut self, handle: &TableFunctionBuilderHandle, link: &dyn FFILink) -> Result<()> {
        self.common.build(handle, link)?;

        let operator = self.operator.build(link)?;
        check_api_call!(
            ffi::duckdb_v2_table_function_set_operator,
            handle.raw(),
            operator.raw(),
            self.input.into()
        )
    }

    /// Register through a connection, consuming the builder.
    #[allow(private_bounds)]
    pub fn register<C: TableFunctionBuilderLink + FFILink>(mut self, link: &C) -> Result<()> {
        let handle = link.create_table_function_handle()?;
        self.build(&handle, link)?;

        link.register_table_function_handle(handle)
    }
}
