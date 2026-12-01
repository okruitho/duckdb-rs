use std::{
    num::NonZeroUsize,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
};

use crate::{
    DuckDBType, Parameters, Result, ToValue,
    bind_arguments::BindArguments,
    connection::{Context, SettingScope},
    data_chunk::DataChunk,
    data_source::{
        DataSourceBuilder, DataSourceCallbacks, DataSourceClaimBatchCallbacks, DataSourceInitGlobalCallbacks,
        DataSourceInitLocalCallbacks, DataSourceMetricsCallbacks, DataSourcePartitionDataCallbacks,
        DataSourceProgressCallbacks, ExecInfo, InitGlobalInfo, InitLocalInfo, MetricsInfo, PartitionDataInfo,
        ScanMetric,
    },
    enums::{FunctionPropertyStability, TableFunctionProperty},
    environment::{Environment, StorageLocation},
    error::Error,
    expression::ExpressionType,
    logical_type::LogicalTypeID,
    metrics::QueryMetricsNode,
    signature::{FunctionParameter, SignatureBuilder},
    table_function::{
        BindFunctionHandle, ColumnIndex, OrderPreservation, PartitioningData, PushdownData,
        TableFilterPushdownCallbacks, TableFunctionBuilder, TableFunctionCallbacks, TablePartitionInfo,
        TablePartitioningCallbacks, TableStatsCallbacks, TableToStringCallbacks, TableVirtualColumn,
    },
    types::HugeInt,
};

#[test]
fn test_table_function() -> Result<()> {
    struct BindData {
        size: usize,
        accepted_threshold: Mutex<Option<i32>>,
    }

    struct GlobalStateCounter {
        max_rounds: usize,
        count: Mutex<usize>,
    }

    struct MyTableFunction {
        pushdown_called: Arc<AtomicBool>,
    }

    struct MyScan {
        base: i32,
        progress_called: Arc<AtomicBool>,
    }

    impl TableFunctionCallbacks for MyTableFunction {
        type BindData = BindData;

        fn bind(
            &self,
            context: &Context,
            arguments: BindArguments<'_>,
            bind_handle: BindFunctionHandle<'_>,
        ) -> Result<Self::BindData> {
            let arg = arguments.arg(0)?;
            let value = arg.value()?.unwrap();

            assert_eq!(arg.logical_type()?.id()?, LogicalTypeID::Integer);
            assert_eq!(value.dbg_string()?, "10");

            bind_handle.add_result_column("out", &i32::logical_type(context)?)?;

            bind_handle.set_cardinality(1_000 * 10, true)?;
            bind_handle.set_order(OrderPreservation::None)?;

            Ok(BindData {
                size: value.get::<i32>()?.unwrap() as usize,
                accepted_threshold: Mutex::new(None),
            })
        }
    }

    impl DataSourceCallbacks for MyScan {
        type BindData = BindData;
        type GlobalState = GlobalStateCounter;
        type LocalState = i32;

        fn exec(
            &self,
            _context: &Context,
            bind_data: &Self::BindData,
            local_state: Option<&mut Self::LocalState>,
            global_state: Option<&Self::GlobalState>,
            output: &mut DataChunk<'_>,
            _exec_info: ExecInfo<'_>,
        ) -> Result<()> {
            let mut output_vector = output.get_vector_at_mut::<i32>(0)?;

            let global_state = global_state.unwrap();
            let mut count = global_state.count.lock().unwrap();

            if *count >= global_state.max_rounds {
                output_vector.set_size(0)?;
                return Ok(());
            }

            output_vector.set_size(bind_data.size)?;

            let local_offset = local_state.unwrap();
            let user_offset = self.base;
            let threshold = *bind_data.accepted_threshold.lock().unwrap();

            let mut written = 0;
            for i in 0..bind_data.size {
                let item = i as i32 + *local_offset + user_offset;
                if threshold.is_some_and(|threshold| item <= threshold) {
                    continue;
                }
                output_vector.writer()?.set(written, &item)?;
                written += 1;
            }
            output_vector.set_size(written)?;

            *count += 1;

            Ok(())
        }
    }

    impl DataSourceInitGlobalCallbacks for MyScan {
        fn init_global(
            &self,
            context: &Context,
            bind_data: &Self::BindData,
            info: InitGlobalInfo<'_>,
        ) -> Result<Self::GlobalState> {
            assert_eq!(bind_data.size, 10);
            assert_eq!(info.count()?, 1);
            context.config()?;
            info.set_max_threads(NonZeroUsize::new(12).unwrap())?;

            Ok(GlobalStateCounter {
                max_rounds: 1_000,
                count: Mutex::new(0),
            })
        }
    }

    impl DataSourceInitLocalCallbacks for MyScan {
        fn init_local(
            &self,
            _context: &Context,
            bind_data: &Self::BindData,
            global_state: Option<&Self::GlobalState>,
            info: InitLocalInfo<'_>,
        ) -> Result<Self::LocalState> {
            assert_eq!(bind_data.size, 10);
            assert_eq!(global_state.map(|state| state.max_rounds), Some(1_000));
            assert_eq!(info.count()?, 1);
            Ok(100)
        }
    }

    impl DataSourceProgressCallbacks for MyScan {
        fn progress(
            &self,
            _context: &Context,
            bind_data: &Self::BindData,
            global_state: Option<&Self::GlobalState>,
        ) -> Result<Option<f64>> {
            assert_eq!(bind_data.size, 10);
            let global_state = global_state.unwrap();
            let prog = global_state
                .count
                .lock()
                .map(|count| Some(*count as f64 / global_state.max_rounds as f64))
                .map_err(|e| Error::api_error(format!("Failed to acquire lock on global state: {}", e)))?;

            assert!(prog.is_some_and(|fraction| (0.0..=1.0).contains(&fraction)));
            self.progress_called.store(true, Ordering::SeqCst);
            Ok(prog)
        }
    }

    impl TableFilterPushdownCallbacks for MyTableFunction {
        fn pushdown_filter(
            &self,
            context: &Context,
            bind_data: &Self::BindData,
            pushdown_data: PushdownData<'_>,
        ) -> Result<()> {
            self.pushdown_called.store(true, Ordering::SeqCst);

            assert_eq!(pushdown_data.count()?, 1);
            assert_eq!(pushdown_data.get_column_index(0)?, ColumnIndex::Declared(0));
            assert_eq!(pushdown_data.filter_count()?, 1);

            let filter = pushdown_data.filter(0)?;

            assert_eq!(filter.expression_type()?, ExpressionType::CompareGreaterThan);
            assert_eq!(filter.function_name()?, ">");
            assert_eq!(filter.child_count()?, 2);

            let column_ref = filter.child(0)?;
            assert_eq!(column_ref.expression_type()?, ExpressionType::BoundColumnRef);
            assert_eq!(column_ref.reference_index()?, 0);

            let constant = filter.child(1)?;
            assert_eq!(constant.expression_type()?, ExpressionType::ValueConstant);
            assert_eq!(constant.return_type()?, i32::logical_type(context)?);

            let threshold = constant
                .get_constant_value()?
                .get::<i32>()?
                .expect("filter constant must not be NULL");

            *bind_data.accepted_threshold.lock().unwrap() = Some(threshold);

            // We take full responsibility for enforcing this filter in `exec`,
            // so DuckDB does not need to re-check it on our output rows.
            pushdown_data.accept_pushdown(0)?;

            Ok(())
        }
    }
    let env = Environment::new()?;
    let instance = env.open(StorageLocation::InMemory)?;
    let conn = instance.connect()?;

    conn.config()?
        .set_text("enable_progress_bar_print", "false", SettingScope::Session)?;
    conn.config()?
        .set_text("enable_progress_bar", "true", SettingScope::Session)?;

    let pushdown_called = Arc::new(AtomicBool::new(false));
    let progress_called = Arc::new(AtomicBool::new(false));

    TableFunctionBuilder::new(
        "my_table_function",
        SignatureBuilder::new().param(FunctionParameter::new::<i32>("offset")),
        MyTableFunction {
            pushdown_called: pushdown_called.clone(),
        },
        DataSourceBuilder::new(MyScan {
            base: 42,
            progress_called: progress_called.clone(),
        })
        .with_init_global()
        .with_init_local()
        .with_progress(),
    )
    .with_filter_pushdown()
    .register(&conn)?;

    // Each batch starts at 142; the pushed filter keeps 146..152.
    let mut result = conn.query("SELECT * FROM my_table_function(10) WHERE out > 145", Parameters::None)?;

    let mut row_count = 0;

    while let Some(chunk) = result.next_chunk()? {
        let reader = chunk.get_vector_at::<i32>(0)?.reader()?;

        row_count += reader.len();

        for i in 0..reader.len() {
            let value = reader.get(i)?;

            assert!(value.is_some_and(|v| (146..152).contains(v)));
        }
    }

    assert!(
        pushdown_called.load(Ordering::SeqCst),
        "pushdown_filter was never called"
    );
    assert!(progress_called.load(Ordering::SeqCst), "progress was never called");
    assert_eq!(row_count, 1_000 * (152 - 146));

    Ok(())
}

#[test]
fn test_table_function_partitioning() -> Result<()> {
    const BATCH_COUNT: usize = 8;
    const ROWS_PER_BATCH: usize = 4;

    /// The batch a worker most recently produced, reported back to DuckDB by
    /// `partition_data`. Every batch carries a single distinct `part` value.
    struct ProducedBatch {
        batch_index: usize,
        part: i32,
    }

    struct PartitionedFunction {
        partitioning_calls: Arc<AtomicUsize>,
    }

    struct PartitionedScan {
        partition_data_calls: Arc<AtomicUsize>,
        partition_value_calls: Arc<AtomicUsize>,
        local_init_calls: Arc<AtomicUsize>,
    }

    impl TableFunctionCallbacks for PartitionedFunction {
        type BindData = ();

        fn bind(
            &self,
            context: &Context,
            _arguments: BindArguments<'_>,
            bind_handle: BindFunctionHandle<'_>,
        ) -> Result<Self::BindData> {
            bind_handle.add_result_column("part", &i32::logical_type(context)?)?;
            bind_handle.add_result_column("val", &i32::logical_type(context)?)?;
            bind_handle.set_order(OrderPreservation::Insertion)?;

            Ok(())
        }
    }

    impl DataSourceCallbacks for PartitionedScan {
        type BindData = ();
        type GlobalState = AtomicUsize;
        type LocalState = Option<ProducedBatch>;

        fn exec(
            &self,
            _context: &Context,
            _bind_data: &Self::BindData,
            local_state: Option<&mut Self::LocalState>,
            global_state: Option<&Self::GlobalState>,
            output: &mut DataChunk<'_>,
            _exec_info: ExecInfo<'_>,
        ) -> Result<()> {
            let batch_index = global_state.unwrap().fetch_add(1, Ordering::SeqCst);

            let [parts, values] = output.get_vector_array_mut([0, 1])?;
            let (mut parts, mut values) = (parts.cast::<i32>()?, values.cast::<i32>()?);

            if batch_index >= BATCH_COUNT {
                parts.set_size(0)?;
                return Ok(());
            }

            let part = batch_index as i32;

            parts.set_size(ROWS_PER_BATCH)?;
            values.set_size(ROWS_PER_BATCH)?;

            for row in 0..ROWS_PER_BATCH {
                parts.writer()?.set(row, &part)?;
                values.writer()?.set(row, &(row as i32))?;
            }

            // `partition_data` runs on this thread, right after this batch.
            *local_state.unwrap() = Some(ProducedBatch { batch_index, part });

            Ok(())
        }
    }

    impl DataSourceInitGlobalCallbacks for PartitionedScan {
        fn init_global(&self, _: &Context, _: &(), info: InitGlobalInfo<'_>) -> Result<Self::GlobalState> {
            info.set_max_threads(NonZeroUsize::new(4).unwrap())?;
            Ok(AtomicUsize::new(0))
        }
    }

    impl DataSourceInitLocalCallbacks for PartitionedScan {
        fn init_local(
            &self,
            _: &Context,
            _: &(),
            _: Option<&Self::GlobalState>,
            _: InitLocalInfo<'_>,
        ) -> Result<Self::LocalState> {
            self.local_init_calls.fetch_add(1, Ordering::SeqCst);
            Ok(None)
        }
    }

    impl TablePartitioningCallbacks for PartitionedFunction {
        fn partitioning(
            &self,
            _context: &Context,
            _bind_data: &Self::BindData,
            partitioning_data: PartitioningData<'_>,
        ) -> Result<TablePartitionInfo> {
            self.partitioning_calls.fetch_add(1, Ordering::SeqCst);

            let column_count = partitioning_data.count()?;

            // Only the `part` column on its own describes our partitions.
            let single_value = column_count == 1 && partitioning_data.get_column_index(0)? == 0;

            Ok(if single_value {
                TablePartitionInfo::SingleValuePartitions
            } else {
                TablePartitionInfo::NotPartitioned
            })
        }
    }

    impl DataSourcePartitionDataCallbacks for PartitionedScan {
        fn partition_data(
            &self,
            context: &Context,
            _bind_data: &Self::BindData,
            local_state: Option<&mut Self::LocalState>,
            _global_state: Option<&Self::GlobalState>,
            partition_data: PartitionDataInfo<'_>,
        ) -> Result<usize> {
            self.partition_data_calls.fetch_add(1, Ordering::SeqCst);

            // DuckDB only asks when it needs the ordering position, the
            // partitioning column values, or both.
            assert!(partition_data.requires_batch_index()? || partition_data.requires_partition_columns()?);

            let batch = local_state
                .and_then(|state| state.as_ref())
                .expect("partition data is only requested after a batch was produced");

            if partition_data.requires_partition_columns()? {
                self.partition_value_calls.fetch_add(1, Ordering::SeqCst);
                for index in 0..partition_data.count()? {
                    // We only ever claim single-value partitions for `part`.
                    assert_eq!(partition_data.get_column_index(index)?, 0);

                    partition_data.set_partition_value(index, &batch.part.value(context)?)?;
                }
            } else {
                assert_eq!(partition_data.count()?, 0);
            }

            Ok(batch.batch_index)
        }
    }

    let env = Environment::new()?;
    let instance = env.open(StorageLocation::InMemory)?;
    let conn = instance.connect()?;

    let partitioning_calls = Arc::new(AtomicUsize::new(0));
    let partition_data_calls = Arc::new(AtomicUsize::new(0));
    let partition_value_calls = Arc::new(AtomicUsize::new(0));
    let local_init_calls = Arc::new(AtomicUsize::new(0));
    conn.config()?.set_text("threads", "4", SettingScope::Default)?;

    TableFunctionBuilder::new(
        "partitioned_range",
        SignatureBuilder::new(),
        PartitionedFunction {
            partitioning_calls: partitioning_calls.clone(),
        },
        DataSourceBuilder::new(PartitionedScan {
            partition_data_calls: partition_data_calls.clone(),
            partition_value_calls: partition_value_calls.clone(),
            local_init_calls: local_init_calls.clone(),
        })
        .with_init_global()
        .with_init_local(),
    )
    .with_partitioning()
    .register(&conn)?;

    // Grouping on `part` lets the optimizer ask whether our partitions carry a
    // single distinct value for it, which turns the hash aggregate into a
    // partitioned one and makes DuckDB request our partition data.
    let mut result = conn.query(
        "SELECT part, sum(val) FROM partitioned_range() GROUP BY part ORDER BY part",
        Parameters::None,
    )?;

    let mut rows = Vec::new();

    while let Some(chunk) = result.next_chunk()? {
        let parts = chunk.get_vector_at::<i32>(0)?.reader()?;
        let sums = chunk.get_vector_at::<HugeInt>(1)?.reader()?;

        for row in 0..parts.len() {
            rows.push((
                *parts.get(row)?.unwrap(),
                crate::value::from_hugeint(*sums.get(row)?.unwrap()),
            ));
        }
    }

    let expected_sum = (0..ROWS_PER_BATCH).sum::<usize>() as i128;

    assert_eq!(
        rows,
        (0..BATCH_COUNT as i32)
            .map(|part| (part, expected_sum))
            .collect::<Vec<_>>()
    );

    assert!(
        partitioning_calls.load(Ordering::SeqCst) > 0,
        "partitioning was never called"
    );
    assert!(
        partition_data_calls.load(Ordering::SeqCst) > 0,
        "partition_data was never called"
    );
    assert!(
        partition_value_calls.load(Ordering::SeqCst) > 0,
        "partitioning column values were never requested"
    );

    let mut scan = conn.query("SELECT part, val FROM partitioned_range()", Parameters::None)?;
    let mut ordered_rows = Vec::new();
    while let Some(chunk) = scan.next_chunk()? {
        let parts = chunk.get_vector_at::<i32>(0)?.reader()?;
        let values = chunk.get_vector_at::<i32>(1)?.reader()?;
        for row in 0..parts.len() {
            ordered_rows.push((*parts.get(row)?.unwrap(), *values.get(row)?.unwrap()));
        }
    }
    assert_eq!(
        ordered_rows,
        (0..BATCH_COUNT as i32)
            .flat_map(|part| (0..ROWS_PER_BATCH as i32).map(move |value| (part, value)))
            .collect::<Vec<_>>()
    );

    let mut plan = conn.query(
        "EXPLAIN SELECT val, count(*) FROM partitioned_range() GROUP BY val",
        Parameters::None,
    )?;
    let mut plan_rows = 0;
    while let Some(chunk) = plan.next_chunk()? {
        let plans = chunk.get_vector_at::<String>(1)?.reader()?;
        for row in 0..plans.len() {
            let text = plans.get(row)?.expect("EXPLAIN plan is not NULL");
            assert!(!text.contains("Partitioned Aggregate"));
            plan_rows += 1;
        }
    }
    assert!(plan_rows > 0);

    Ok(())
}

#[derive(Default)]
struct TableLifecycleCounter {
    created: AtomicUsize,
    dropped: AtomicUsize,
}

struct TableLifecycleToken(Arc<TableLifecycleCounter>);

impl TableLifecycleToken {
    fn new(counter: &Arc<TableLifecycleCounter>) -> Self {
        counter.created.fetch_add(1, Ordering::SeqCst);
        Self(counter.clone())
    }
}

impl Drop for TableLifecycleToken {
    fn drop(&mut self) {
        self.0.dropped.fetch_add(1, Ordering::SeqCst);
    }
}

struct ProjectionBindData {
    rows: usize,
    cursor: AtomicUsize,
    _lifetime: TableLifecycleToken,
}

struct ProjectionScan {
    states: bool,
    max_threads: Result<Option<NonZeroUsize>>,
    counters: [Arc<TableLifecycleCounter>; 4],
    mappings: Arc<Mutex<Vec<Vec<usize>>>>,
    _lifetime: TableLifecycleToken,
}

impl ProjectionScan {
    /// One instance binds and another scans; both count as user data.
    fn register(
        conn: &crate::connection::Connection,
        name: &str,
        states: bool,
        max_threads: Result<Option<NonZeroUsize>>,
        counters: &[Arc<TableLifecycleCounter>; 4],
        mappings: &Arc<Mutex<Vec<Vec<usize>>>>,
    ) -> Result<()> {
        let new = || ProjectionScan {
            states,
            max_threads: max_threads.clone(),
            counters: counters.clone(),
            mappings: mappings.clone(),
            _lifetime: TableLifecycleToken::new(&counters[0]),
        };
        let source = DataSourceBuilder::new(new());
        let source = if states {
            source.with_init_global().with_init_local()
        } else {
            source
        };
        TableFunctionBuilder::new(
            name,
            SignatureBuilder::new().param(FunctionParameter::new::<i32>("rows")),
            new(),
            source,
        )
        .with_projection_pushdown(true)
        .register(conn)
    }
}

impl TableFunctionCallbacks for ProjectionScan {
    type BindData = ProjectionBindData;

    fn bind(
        &self,
        context: &Context,
        arguments: BindArguments<'_>,
        bind_handle: BindFunctionHandle<'_>,
    ) -> Result<Self::BindData> {
        let rows = arguments.arg(0)?.resolved_value::<i32>()?.flatten().unwrap_or(0);

        let logical_type = i32::logical_type(context)?;
        bind_handle.add_result_column("first", &logical_type)?;
        bind_handle.add_result_column("second", &logical_type)?;
        Ok(ProjectionBindData {
            rows: rows as usize,
            cursor: AtomicUsize::new(0),
            _lifetime: TableLifecycleToken::new(&self.counters[1]),
        })
    }
}

impl DataSourceInitGlobalCallbacks for ProjectionScan {
    fn init_global(
        &self,
        _context: &Context,
        _bind_data: &Self::BindData,
        columns: InitGlobalInfo<'_>,
    ) -> Result<Self::GlobalState> {
        let state = TableLifecycleToken::new(&self.counters[2]);
        let mapping = (0..columns.count()?)
            .map(|index| Ok(columns.get_column_index(index)?.declared().expect("no virtual columns")))
            .collect::<Result<Vec<_>>>()?;
        assert!(columns.get_column_index(columns.count()?).is_err());
        self.mappings.lock().unwrap().push(mapping);
        if let Some(max_threads) = self.max_threads.clone()? {
            columns.set_max_threads(max_threads)?;
        }
        Ok(state)
    }
}

impl DataSourceInitLocalCallbacks for ProjectionScan {
    fn init_local(
        &self,
        _context: &Context,
        _bind_data: &Self::BindData,
        global_state: Option<&Self::GlobalState>,
        columns: InitLocalInfo<'_>,
    ) -> Result<Self::LocalState> {
        assert!(global_state.is_some());
        assert!(columns.count()? > 0);
        Ok(TableLifecycleToken::new(&self.counters[3]))
    }
}

impl DataSourceCallbacks for ProjectionScan {
    type BindData = ProjectionBindData;
    type GlobalState = TableLifecycleToken;
    type LocalState = TableLifecycleToken;

    fn exec(
        &self,
        _context: &Context,
        bind_data: &Self::BindData,
        local_state: Option<&mut Self::LocalState>,
        global_state: Option<&Self::GlobalState>,
        output: &mut DataChunk<'_>,
        columns: ExecInfo<'_>,
    ) -> Result<()> {
        assert_eq!(global_state.is_some(), self.states);
        assert_eq!(local_state.is_some(), self.states);
        let start = bind_data.cursor.fetch_add(1_000, Ordering::SeqCst);
        let size = bind_data.rows.saturating_sub(start).min(1_000);
        for position in 0..columns.count()? {
            let declared = columns
                .get_column_index(position)?
                .declared()
                .expect("no virtual columns");
            let mut vector = output.get_vector_at_mut::<i32>(position)?;
            vector.set_size(size)?;
            for row in 0..size {
                vector.writer()?.set(row, &((start + row + declared * 10_000) as i32))?;
            }
        }
        assert!(columns.get_column_index(columns.count()?).is_err());
        Ok(())
    }
}

#[test]
fn test_table_function_projection_lifecycle() -> Result<()> {
    for states in [false, true] {
        let counters = std::array::from_fn(|_| Arc::new(TableLifecycleCounter::default()));
        let mappings = Arc::new(Mutex::new(Vec::new()));
        {
            let env = Environment::new()?;
            let instance = env.open(StorageLocation::InMemory)?;
            let conn = instance.connect()?;
            ProjectionScan::register(&conn, "projection_scan", states, Ok(None), &counters, &mappings)?;

            let mut result = conn.query("SELECT second FROM projection_scan(5000)", Parameters::None)?;
            let mut rows = Vec::new();
            while let Some(chunk) = result.next_chunk()? {
                let reader = chunk.get_vector_at::<i32>(0)?.reader()?;
                for row in 0..reader.len() {
                    rows.push(reader.get(row)?.copied());
                }
            }
            assert_eq!(rows, (10_000..15_000).map(Some).collect::<Vec<_>>());
            assert_eq!(mappings.lock().unwrap().contains(&vec![1]), states);

            let mut count = conn.query("SELECT count(*) FROM projection_scan(5000)", Parameters::None)?;
            let chunk = count.next_chunk()?.expect("count returns one row");
            assert_eq!(chunk.get_vector_at::<i64>(0)?.reader()?.get(0)?, Some(&5_000));
            assert!(count.next_chunk()?.is_none());
            assert_eq!(mappings.lock().unwrap().contains(&vec![0]), states);

            let mut empty = conn.query("SELECT * FROM projection_scan(NULL)", Parameters::None)?;
            assert!(empty.next_chunk()?.is_none());
        }
        for (index, counter) in counters.iter().enumerate() {
            let created = counter.created.load(Ordering::SeqCst);
            assert_eq!(created, counter.dropped.load(Ordering::SeqCst));
            assert_eq!(created > 0, index < 2 || states);
        }
    }
    Ok(())
}

#[test]
fn test_table_function_max_threads_error() -> Result<()> {
    let counters = std::array::from_fn(|_| Arc::new(TableLifecycleCounter::default()));
    {
        let env = Environment::new()?;
        let instance = env.open(StorageLocation::InMemory)?;
        let conn = instance.connect()?;
        ProjectionScan::register(
            &conn,
            "max_threads_error",
            true,
            Err(Error::invalid_input("max threads unavailable")),
            &counters,
            &Arc::new(Mutex::new(Vec::new())),
        )?;
        let error = conn
            .query("SELECT * FROM max_threads_error(1)", Parameters::None)
            .and_then(|mut result| result.drain())
            .expect_err("init_global error must fail the scan");
        assert!(error.message.contains("max threads unavailable"), "{error}");
    }
    for counter in &counters {
        assert_eq!(
            counter.created.load(Ordering::SeqCst),
            counter.dropped.load(Ordering::SeqCst)
        );
    }
    assert!(counters[2].created.load(Ordering::SeqCst) > 0);
    Ok(())
}

const CLAIM_BATCH_ROWS: usize = 1_000;

#[derive(Clone, Default)]
struct BatchedRange {
    claimed: Arc<AtomicUsize>,
    exec_calls: Arc<AtomicUsize>,
}

impl TableFunctionCallbacks for BatchedRange {
    type BindData = (usize, Option<usize>);

    fn bind(
        &self,
        context: &Context,
        arguments: BindArguments<'_>,
        bind_handle: BindFunctionHandle<'_>,
    ) -> Result<Self::BindData> {
        let argument = |index: usize| -> Result<Option<usize>> {
            let value = arguments.arg(index)?.resolved_value::<i32>()?;
            Ok(value.flatten().map(|x| x as usize))
        };
        bind_handle.add_result_column("i", &i64::logical_type(context)?)?;
        Ok((argument(0)?.unwrap(), argument(1)?))
    }
}

impl DataSourceInitGlobalCallbacks for BatchedRange {
    fn init_global(&self, _: &Context, _: &Self::BindData, info: InitGlobalInfo<'_>) -> Result<AtomicUsize> {
        info.set_max_threads(NonZeroUsize::new(4).unwrap())?;
        Ok(AtomicUsize::new(0))
    }
}

impl DataSourceInitLocalCallbacks for BatchedRange {
    fn init_local(
        &self,
        _: &Context,
        _: &Self::BindData,
        _: Option<&AtomicUsize>,
        _: InitLocalInfo<'_>,
    ) -> Result<Self::LocalState> {
        Ok(None)
    }
}

impl DataSourceCallbacks for BatchedRange {
    type BindData = (usize, Option<usize>);
    type GlobalState = AtomicUsize;
    type LocalState = Option<std::ops::Range<usize>>;

    fn exec(
        &self,
        _context: &Context,
        _bind_data: &Self::BindData,
        local_state: Option<&mut Self::LocalState>,
        _global_state: Option<&Self::GlobalState>,
        output: &mut DataChunk<'_>,
        _exec_info: ExecInfo<'_>,
    ) -> Result<()> {
        self.exec_calls.fetch_add(1, Ordering::SeqCst);
        // An empty output chunk signals that the next batch can be claimed.
        let Some(batch) = local_state.unwrap().take() else {
            return Ok(());
        };
        assert!(batch.len() <= output.capacity()?);

        let mut vector = output.get_vector_at_mut::<i64>(0)?;
        vector.set_size(batch.len())?;
        for (row, value) in batch.enumerate() {
            vector.writer()?.set(row, &(value as i64))?;
        }
        Ok(())
    }
}

impl DataSourceClaimBatchCallbacks for BatchedRange {
    fn claim_batch(
        &self,
        _context: &Context,
        &(rows, fail_at): &Self::BindData,
        local_state: Option<&mut Self::LocalState>,
        global_state: Option<&Self::GlobalState>,
    ) -> Result<bool> {
        let batch = global_state.unwrap().fetch_add(1, Ordering::SeqCst);
        if fail_at == Some(batch) {
            return Err(Error::invalid_input(format!("cannot claim batch {batch}")));
        }
        let start = batch * CLAIM_BATCH_ROWS;
        if start >= rows {
            return Ok(false);
        }

        self.claimed.fetch_add(1, Ordering::SeqCst);
        *local_state.unwrap() = Some(start..(start + CLAIM_BATCH_ROWS).min(rows));
        Ok(true)
    }
}

#[test]
fn test_table_function_claim_batch() -> Result<()> {
    let env = Environment::new()?;
    let conn = env.open(StorageLocation::InMemory)?.connect()?;
    conn.config()?.set_text("threads", "4", SettingScope::Default)?;

    let reader = BatchedRange::default();
    let (claimed, exec_calls) = (reader.claimed.clone(), reader.exec_calls.clone());
    TableFunctionBuilder::new(
        "batched_range",
        SignatureBuilder::new()
            .param(FunctionParameter::new::<i32>("rows"))
            .param(FunctionParameter::new::<i32>("fail_at")),
        reader.clone(),
        DataSourceBuilder::new(reader)
            .with_init_global()
            .with_init_local()
            .with_claim_batch(),
    )
    .register(&conn)?;

    let mut result = conn.query("SELECT i FROM batched_range(10500, NULL)", Parameters::None)?;
    let mut rows = Vec::new();
    while let Some(chunk) = result.next_chunk()? {
        let reader = chunk.get_vector_at::<i64>(0)?.reader()?;
        for row in 0..reader.len() {
            rows.push(*reader.get(row)?.unwrap());
        }
    }
    drop(result);
    rows.sort_unstable();
    assert_eq!(rows, (0..10_500).collect::<Vec<_>>());
    // Each batch needs one exec call for its rows and one empty call to mark its end.
    assert_eq!(claimed.swap(0, Ordering::SeqCst), 11);
    assert_eq!(exec_calls.swap(0, Ordering::SeqCst), 2 * 11);

    // If no batch is available, the scan ends without calling exec.
    let mut result = conn.query("SELECT i FROM batched_range(0, NULL)", Parameters::None)?;
    assert!(result.next_chunk()?.is_none());
    drop(result);
    assert_eq!(claimed.load(Ordering::SeqCst), 0);
    assert_eq!(exec_calls.load(Ordering::SeqCst), 0);

    let error = conn
        .execute("SELECT count(*) FROM batched_range(10500, 3)", Parameters::None)
        .unwrap_err();
    assert!(error.message.contains("cannot claim batch 3"), "{error}");
    Ok(())
}

#[test]
fn test_table_function_list_output_child_starts_empty() -> Result<()> {
    use crate::types::List;

    #[derive(Clone, Default)]
    struct Pairs(Arc<Mutex<Vec<(usize, usize)>>>);

    impl TableFunctionCallbacks for Pairs {
        type BindData = ();

        fn bind(&self, context: &Context, _: BindArguments<'_>, bind_handle: BindFunctionHandle<'_>) -> Result<()> {
            bind_handle.add_result_column("l", &List::<i32>::logical_type(context)?)?;
            Ok(())
        }
    }

    impl DataSourceInitGlobalCallbacks for Pairs {
        fn init_global(&self, _: &Context, _: &(), _: InitGlobalInfo<'_>) -> Result<AtomicUsize> {
            Ok(AtomicUsize::new(0))
        }
    }

    impl DataSourceCallbacks for Pairs {
        type BindData = ();
        type GlobalState = AtomicUsize;
        type LocalState = ();

        fn exec(
            &self,
            _: &Context,
            _: &(),
            _: Option<&mut ()>,
            global_state: Option<&AtomicUsize>,
            output: &mut DataChunk<'_>,
            _: ExecInfo<'_>,
        ) -> Result<()> {
            let call = global_state.unwrap().fetch_add(1, Ordering::SeqCst);
            let mut vector = output.get_vector_at_mut::<List<i32>>(0)?;
            let child_len = vector.children().unwrap().get_untyped_vector_at(0)?.len();
            let rows = if call < 3 { 2048 } else { 0 };
            vector.set_size(rows)?;
            vector.set_child_size(2 * rows)?;
            let mut writer = vector.list_writer()?;
            self.0.lock().unwrap().push((child_len, writer.child_offset()));
            for row in 0..rows {
                let value = (call * 2048 + row) as i32;
                writer.set_elements(row, [Some(&value), Some(&value)])?;
            }
            Ok(())
        }
    }

    let env = Environment::new()?;
    let conn = env.open(StorageLocation::InMemory)?.connect()?;
    let pairs = Pairs::default();
    let entries = pairs.0.clone();
    TableFunctionBuilder::new(
        "pairs",
        SignatureBuilder::new(),
        pairs.clone(),
        DataSourceBuilder::new(pairs).with_init_global(),
    )
    .register(&conn)?;
    let mut result = conn.query("SELECT sum(list_sum(l))::BIGINT FROM pairs()", Parameters::None)?;
    let chunk = result.next_chunk()?.unwrap();
    let expected = 2 * (0..3 * 2048_i64).sum::<i64>();
    assert_eq!(chunk.get_vector_at::<i64>(0)?.reader()?.get(0)?, Some(&expected));
    let entries = entries.lock().unwrap().clone();
    assert!(entries.iter().all(|&entry| entry == (0, 0)), "{entries:?}");
    Ok(())
}

#[test]
fn test_table_function_bind_data_chunk_and_swapped_output() -> Result<()> {
    struct CachedRows;

    impl TableFunctionCallbacks for CachedRows {
        type BindData = Mutex<DataChunk<'static>>;

        fn bind(
            &self,
            context: &Context,
            _: BindArguments<'_>,
            bind_handle: BindFunctionHandle<'_>,
        ) -> Result<Self::BindData> {
            bind_handle.add_result_column("v", &i32::logical_type(context)?)?;
            let mut rows = DataChunk::create(context, [i32::logical_type(context)?], true)?;
            let mut vector = rows.get_vector_at_mut::<i32>(0)?;
            vector.set_size(3)?;
            for row in 0..3 {
                vector.writer()?.set(row, &(row as i32 + 1))?;
            }
            Ok(Mutex::new(rows))
        }
    }

    impl DataSourceInitGlobalCallbacks for CachedRows {
        fn init_global(&self, _: &Context, _: &Self::BindData, _: InitGlobalInfo<'_>) -> Result<AtomicBool> {
            Ok(AtomicBool::new(false))
        }
    }

    impl DataSourceCallbacks for CachedRows {
        type BindData = Mutex<DataChunk<'static>>;
        type GlobalState = AtomicBool;
        type LocalState = ();

        fn exec(
            &self,
            context: &Context,
            bind_data: &Self::BindData,
            _: Option<&mut ()>,
            global_state: Option<&AtomicBool>,
            output: &mut DataChunk<'_>,
            _: ExecInfo<'_>,
        ) -> Result<()> {
            if global_state.unwrap().swap(true, Ordering::SeqCst) {
                return Ok(());
            }
            // DuckDB keeps reading the chunk it lent, wherever its view was swapped to.
            let mut lent = DataChunk::create(context, [i32::logical_type(context)?], true)?;
            std::mem::swap(output, &mut lent);
            output.get_vector_at_mut::<i32>(0)?.set_size(1)?;

            let rows = bind_data.lock().unwrap();
            let source = rows.get_vector_at::<i32>(0)?.reader()?;
            let mut target = lent.get_vector_at_mut::<i32>(0)?;
            target.set_size(source.len())?;
            for row in 0..source.len() {
                target.writer()?.set_option(row, source.get(row)?)?;
            }
            Ok(())
        }
    }

    let env = Environment::new()?;
    let conn = env.open(StorageLocation::InMemory)?.connect()?;
    TableFunctionBuilder::new(
        "cached_rows",
        SignatureBuilder::new(),
        CachedRows,
        DataSourceBuilder::new(CachedRows).with_init_global(),
    )
    .register(&conn)?;
    let mut result = conn.query(
        "SELECT list(v ORDER BY v)::VARCHAR FROM cached_rows()",
        Parameters::None,
    )?;
    let chunk = result.next_chunk()?.unwrap();
    assert_eq!(chunk.get_vector_at::<String>(0)?.reader()?.get(0)?, Some("[1, 2, 3]"));
    Ok(())
}

#[test]
fn test_table_function_stats_callback() -> Result<()> {
    const ROWS: usize = 3;

    struct NullScan {
        seen_columns: Arc<Mutex<Vec<usize>>>,
    }

    struct NullRows;

    impl TableFunctionCallbacks for NullScan {
        type BindData = i32;

        fn bind(&self, context: &Context, _: BindArguments<'_>, bind_handle: BindFunctionHandle<'_>) -> Result<i32> {
            let logical_type = i32::logical_type(context)?;
            bind_handle.add_result_column("never_null", &logical_type)?;
            bind_handle.add_result_column("maybe_null", &logical_type)?;
            Ok(7)
        }
    }

    impl DataSourceInitGlobalCallbacks for NullRows {
        fn init_global(&self, _: &Context, _: &i32, _: InitGlobalInfo<'_>) -> Result<AtomicBool> {
            Ok(AtomicBool::new(false))
        }
    }

    impl DataSourceCallbacks for NullRows {
        type BindData = i32;
        type GlobalState = AtomicBool;
        type LocalState = ();

        fn exec(
            &self,
            _: &Context,
            _: &i32,
            _: Option<&mut ()>,
            global_state: Option<&AtomicBool>,
            output: &mut DataChunk<'_>,
            columns: ExecInfo<'_>,
        ) -> Result<()> {
            let rows = if global_state.unwrap().swap(true, Ordering::SeqCst) {
                0
            } else {
                ROWS
            };
            for position in 0..columns.count()? {
                let mut vector = output.get_vector_at_mut::<i32>(position)?;
                vector.set_size(rows)?;
                vector.writer()?.fill_null()?;
            }
            Ok(())
        }
    }

    impl TableStatsCallbacks for NullScan {
        fn stats(
            &self,
            _: &Context,
            bind_data: &i32,
            stats: &mut crate::stats::Stats<'_>,
            column_index: usize,
        ) -> Result<()> {
            assert_eq!(*bind_data, 7);
            assert!(stats.can_have_null()?);
            assert!(stats.can_have_valid()?);
            if column_index == 0 {
                stats.set_can_have_null(false)?;
            }
            self.seen_columns.lock().unwrap().push(column_index);
            Ok(())
        }
    }

    let env = Environment::new()?;
    let conn = env.open(StorageLocation::InMemory)?.connect()?;
    let seen_columns = Arc::new(Mutex::new(Vec::new()));
    TableFunctionBuilder::new(
        "null_scan",
        SignatureBuilder::new(),
        NullScan {
            seen_columns: seen_columns.clone(),
        },
        DataSourceBuilder::new(NullRows).with_init_global(),
    )
    .with_stats()
    .register(&conn)?;

    // Both columns hold only NULLs, so a folded `IS NULL` shows DuckDB applied the reported stats.
    let mut result = conn.query(
        "SELECT never_null IS NULL, maybe_null IS NULL FROM null_scan()",
        Parameters::None,
    )?;
    let mut rows = Vec::new();
    while let Some(chunk) = result.next_chunk()? {
        let never_null = chunk.get_vector_at::<bool>(0)?.reader()?;
        let maybe_null = chunk.get_vector_at::<bool>(1)?.reader()?;
        for row in 0..never_null.len() {
            rows.push((never_null.get(row)?.copied(), maybe_null.get(row)?.copied()));
        }
    }
    assert_eq!(rows, vec![(Some(false), Some(true)); ROWS]);

    let mut seen_columns = seen_columns.lock().unwrap().clone();
    seen_columns.sort_unstable();
    seen_columns.dedup();
    assert_eq!(seen_columns, [0, 1]);
    Ok(())
}

#[test]
fn test_table_function_metrics_callback() -> Result<()> {
    const ROWS: usize = 10_000;
    const ROW_GROUP_SIZE: usize = 1_000;

    #[derive(Default)]
    struct ScanCounters {
        next_row: AtomicUsize,
        rows: AtomicU64,
        row_groups: AtomicU64,
        bytes: AtomicU64,
    }

    struct MetricFunction;

    struct MetricScan {
        reports: Arc<AtomicUsize>,
    }

    impl TableFunctionCallbacks for MetricFunction {
        type BindData = usize;

        fn bind(
            &self,
            context: &Context,
            arguments: BindArguments<'_>,
            bind_handle: BindFunctionHandle<'_>,
        ) -> Result<usize> {
            bind_handle.add_result_column("i", &i64::logical_type(context)?)?;
            Ok(arguments.arg(0)?.resolved_value::<i32>()?.flatten().unwrap() as usize)
        }
    }

    impl DataSourceInitGlobalCallbacks for MetricScan {
        fn init_global(&self, _: &Context, _: &usize, info: InitGlobalInfo<'_>) -> Result<ScanCounters> {
            info.set_max_threads(NonZeroUsize::new(4).unwrap())?;
            Ok(ScanCounters::default())
        }
    }

    impl DataSourceCallbacks for MetricScan {
        type BindData = usize;
        type GlobalState = ScanCounters;
        type LocalState = ();

        fn exec(
            &self,
            _: &Context,
            rows: &usize,
            _: Option<&mut ()>,
            global_state: Option<&ScanCounters>,
            output: &mut DataChunk<'_>,
            _: ExecInfo<'_>,
        ) -> Result<()> {
            let counters = global_state.unwrap();
            let start = counters.next_row.fetch_add(ROW_GROUP_SIZE, Ordering::SeqCst);
            let count = rows.saturating_sub(start).min(ROW_GROUP_SIZE);
            let mut vector = output.get_vector_at_mut::<i64>(0)?;
            vector.set_size(count)?;
            for row in 0..count {
                vector.writer()?.set(row, &((start + row) as i64))?;
            }
            if count > 0 {
                counters.rows.fetch_add(count as u64, Ordering::SeqCst);
                counters.row_groups.fetch_add(1, Ordering::SeqCst);
                counters
                    .bytes
                    .fetch_add((count * size_of::<i64>()) as u64, Ordering::SeqCst);
            }
            Ok(())
        }
    }

    impl DataSourceMetricsCallbacks for MetricScan {
        fn metrics(
            &self,
            _: &Context,
            rows: &usize,
            global_state: Option<&ScanCounters>,
            metrics: MetricsInfo<'_>,
        ) -> Result<()> {
            self.reports.fetch_add(1, Ordering::SeqCst);
            let Some(counters) = global_state else {
                return Ok(());
            };
            metrics.set(ScanMetric::RowsScanned, counters.rows.swap(0, Ordering::SeqCst))?;
            metrics.set(
                ScanMetric::RowGroupsScanned,
                counters.row_groups.swap(0, Ordering::SeqCst),
            )?;
            metrics.set(ScanMetric::TotalRowGroupsToScan, rows.div_ceil(ROW_GROUP_SIZE) as u64)?;
            metrics.set(ScanMetric::BytesScanned, counters.bytes.swap(0, Ordering::SeqCst))
        }
    }

    fn find_operator<'a>(node: QueryMetricsNode<'a>, name: &str) -> Result<Option<QueryMetricsNode<'a>>> {
        for index in 0..node.child_count()? {
            let child = node.child(index)?;
            if child.name()? == name {
                return Ok(Some(child));
            }
            if let Some(found) = find_operator(child, name)? {
                return Ok(Some(found));
            }
        }
        Ok(None)
    }

    let env = Environment::new()?;
    let conn = env.open(StorageLocation::InMemory)?.connect()?;
    conn.config()?.set_text("threads", "4", SettingScope::Default)?;
    let reports = Arc::new(AtomicUsize::new(0));
    TableFunctionBuilder::new(
        "metric_scan",
        SignatureBuilder::new().param(FunctionParameter::new::<i32>("rows")),
        MetricFunction,
        DataSourceBuilder::new(MetricScan {
            reports: reports.clone(),
        })
        .with_init_global()
        .with_metrics(),
    )
    .register(&conn)?;

    let metrics = [
        ScanMetric::RowsScanned,
        ScanMetric::RowGroupsScanned,
        ScanMetric::TotalRowGroupsToScan,
        ScanMetric::BytesScanned,
    ];
    let tracked = metrics.map(|metric| format!("'{}'", metric.name())).join(", ");
    conn.execute(format!("SET tracked_metrics = [{tracked}]"), Parameters::None)?;
    conn.config()?
        .set_text("enable_profiling", "no_output", SettingScope::Session)?;
    conn.set_profiling(true)?;

    let mut result = conn.query(format!("SELECT count(*) FROM metric_scan({ROWS})"), Parameters::None)?;
    let chunk = result.next_chunk()?.unwrap();
    assert_eq!(
        chunk.get_vector_at::<i64>(0)?.reader()?.get(0)?.copied(),
        Some(ROWS as i64)
    );
    drop(chunk);
    drop(result);
    assert!(reports.load(Ordering::SeqCst) > 0);

    let query_metrics = conn.query_metrics()?;
    let scan = find_operator(query_metrics.root()?, "TABLE_SCAN")?.expect("TABLE_SCAN node");
    let reported = metrics.map(|metric| {
        scan.get_by_name(metric.name())
            .unwrap()
            .unwrap_or_else(|| panic!("{} missing", metric.name()))
            .get::<u64>()
            .unwrap()
            .unwrap()
    });
    let row_groups = ROWS.div_ceil(ROW_GROUP_SIZE) as u64;
    assert_eq!(
        reported,
        [ROWS as u64, row_groups, row_groups, (ROWS * size_of::<i64>()) as u64]
    );
    Ok(())
}

/// Emits `rows` rows of `value * 10` per declared column, and `file_row_number` for the virtual one.
struct PlanFunction {
    fail_to_string: bool,
}

struct PlanBindData {
    rows: usize,
    label: String,
    fail_to_string: bool,
}

struct PlanScan {
    columns: Arc<Mutex<Vec<Vec<ColumnIndex>>>>,
}

impl TableFunctionCallbacks for PlanFunction {
    type BindData = PlanBindData;

    fn bind(
        &self,
        context: &Context,
        _arguments: BindArguments<'_>,
        bind_handle: BindFunctionHandle<'_>,
    ) -> Result<Self::BindData> {
        bind_handle.add_result_column("x", &i64::logical_type(context)?)?;
        assert_eq!(bind_handle.input_column_count()?, 0);
        Ok(PlanBindData {
            rows: 3,
            label: "the label".into(),
            fail_to_string: self.fail_to_string,
        })
    }
}

impl TableToStringCallbacks for PlanFunction {
    fn table_to_string<F: Fn(&str, &str) -> Result<()>>(
        &self,
        bind_data: &Self::BindData,
        add_callback: F,
    ) -> Result<()> {
        if bind_data.fail_to_string {
            return Err(Error::invalid_input("to_string refused"));
        }
        add_callback("Label", "replaced")?;
        add_callback("Rows", &bind_data.rows.to_string())?;
        add_callback("Label", &bind_data.label)?;
        assert!(add_callback("", "empty key").is_err());
        Ok(())
    }
}

impl DataSourceInitGlobalCallbacks for PlanScan {
    fn init_global(
        &self,
        _context: &Context,
        _bind_data: &Self::BindData,
        info: InitGlobalInfo<'_>,
    ) -> Result<Self::GlobalState> {
        let columns = (0..info.count()?)
            .map(|index| info.get_column_index(index))
            .collect::<Result<Vec<_>>>()?;
        self.columns.lock().unwrap().push(columns);
        Ok(AtomicBool::new(false))
    }
}

impl DataSourceCallbacks for PlanScan {
    type BindData = PlanBindData;
    type GlobalState = AtomicBool;
    type LocalState = ();

    fn exec(
        &self,
        _context: &Context,
        bind_data: &Self::BindData,
        _local_state: Option<&mut Self::LocalState>,
        global_state: Option<&Self::GlobalState>,
        output: &mut DataChunk<'_>,
        columns: ExecInfo<'_>,
    ) -> Result<()> {
        let done = global_state.unwrap().swap(true, Ordering::SeqCst);
        let rows = if done { 0 } else { bind_data.rows };
        for position in 0..columns.count()? {
            let mut vector = output.get_vector_at_mut::<i64>(position)?;
            vector.set_size(rows)?;
            let scale = match columns.get_column_index(position)? {
                ColumnIndex::Declared(_) => 10,
                ColumnIndex::Virtual(TableVirtualColumn::FileRowNumber) => 1,
            };
            for row in 0..rows {
                vector.writer()?.set(row, &(row as i64 * scale))?;
            }
        }
        Ok(())
    }
}

impl TableFilterPushdownCallbacks for PlanScanRecorder {
    fn pushdown_filter(
        &self,
        _context: &Context,
        _bind_data: &Self::BindData,
        pushdown_data: PushdownData<'_>,
    ) -> Result<()> {
        let columns = (0..pushdown_data.count()?)
            .map(|index| pushdown_data.get_column_index(index))
            .collect::<Result<Vec<_>>>()?;
        self.pushdown_columns.lock().unwrap().extend(columns);
        Ok(())
    }
}

/// Binds like [`PlanFunction`] and records the columns offered for filter pushdown.
struct PlanScanRecorder {
    pushdown_columns: Arc<Mutex<Vec<ColumnIndex>>>,
}

impl TableFunctionCallbacks for PlanScanRecorder {
    type BindData = PlanBindData;

    fn bind(
        &self,
        context: &Context,
        arguments: BindArguments<'_>,
        bind_handle: BindFunctionHandle<'_>,
    ) -> Result<Self::BindData> {
        PlanFunction { fail_to_string: false }.bind(context, arguments, bind_handle)
    }
}

fn plan_scan() -> (PlanScan, Arc<Mutex<Vec<Vec<ColumnIndex>>>>) {
    let columns = Arc::new(Mutex::new(Vec::new()));
    let scan = PlanScan {
        columns: columns.clone(),
    };
    (scan, columns)
}

fn query_column_strings(conn: &crate::connection::Connection, sql: &str, column: usize) -> Result<Vec<String>> {
    let mut result = conn.query(sql, Parameters::None)?;
    let mut rows = Vec::new();
    while let Some(chunk) = result.next_chunk()? {
        let reader = chunk.get_vector_at::<String>(column)?.reader()?;
        for row in 0..reader.len() {
            rows.push(reader.get(row)?.unwrap_or("NULL").to_owned());
        }
    }
    Ok(rows)
}

#[test]
fn test_table_function_to_string() -> Result<()> {
    let env = Environment::new()?;
    let conn = env.open(StorageLocation::InMemory)?.connect()?;
    for (name, fail_to_string) in [("described_scan", false), ("failing_description", true)] {
        let (scan, _columns) = plan_scan();
        TableFunctionBuilder::new(
            name,
            SignatureBuilder::new(),
            PlanFunction { fail_to_string },
            DataSourceBuilder::new(scan).with_init_global(),
        )
        .with_to_string()
        .register(&conn)?;
    }

    let plan = query_column_strings(&conn, "EXPLAIN SELECT * FROM described_scan()", 1)?.join("\n");
    let label = plan.find("Label").expect("Label is shown");
    let rows = plan.find("Rows").expect("Rows is shown");
    assert!(
        label < rows,
        "pairs keep the order they were first reported in:\n{plan}"
    );
    assert!(plan.contains("the label"), "{plan}");
    assert!(!plan.contains("replaced"), "{plan}");
    assert!(
        !plan.contains("described_scan"),
        "the reported pairs replace the name:\n{plan}"
    );

    let error = query_column_strings(&conn, "EXPLAIN SELECT * FROM failing_description()", 1).unwrap_err();
    assert!(error.message.contains("to_string refused"), "{error}");
    Ok(())
}

#[test]
fn test_table_function_virtual_column() -> Result<()> {
    let env = Environment::new()?;
    let conn = env.open(StorageLocation::InMemory)?.connect()?;
    let (scan, columns) = plan_scan();
    let pushdown_columns = Arc::new(Mutex::new(Vec::new()));
    TableFunctionBuilder::new(
        "virtual_scan",
        SignatureBuilder::new(),
        PlanScanRecorder {
            pushdown_columns: pushdown_columns.clone(),
        },
        DataSourceBuilder::new(scan).with_init_global(),
    )
    .with_projection_pushdown(true)
    .with_filter_pushdown()
    .add_virtual_column(TableVirtualColumn::FileRowNumber)
    .register(&conn)?;

    // Not one of the result columns: `*` leaves it out, but it is available by name.
    assert_eq!(
        query_column_strings(
            &conn,
            "SELECT column_name FROM (DESCRIBE SELECT * FROM virtual_scan())",
            0
        )?,
        ["x"]
    );
    assert_eq!(
        query_column_strings(
            &conn,
            "SELECT x::VARCHAR, file_row_number::VARCHAR FROM virtual_scan()",
            1
        )?,
        ["0", "1", "2"]
    );
    assert!(columns.lock().unwrap().contains(&vec![
        ColumnIndex::Declared(0),
        ColumnIndex::Virtual(TableVirtualColumn::FileRowNumber)
    ]));

    // Filters on the virtual column are offered with its index too.
    assert_eq!(
        query_column_strings(
            &conn,
            "SELECT file_row_number::VARCHAR FROM virtual_scan() WHERE file_row_number > 0",
            0
        )?,
        ["1", "2"]
    );
    assert!(
        pushdown_columns
            .lock()
            .unwrap()
            .contains(&ColumnIndex::Virtual(TableVirtualColumn::FileRowNumber))
    );
    Ok(())
}

#[test]
fn test_table_function_virtual_column_requires_projection_pushdown() -> Result<()> {
    let env = Environment::new()?;
    let conn = env.open(StorageLocation::InMemory)?.connect()?;
    let (scan, _columns) = plan_scan();
    let error = TableFunctionBuilder::new(
        "virtual_without_pushdown",
        SignatureBuilder::new(),
        PlanFunction { fail_to_string: false },
        DataSourceBuilder::new(scan).with_init_global(),
    )
    .add_virtual_column(TableVirtualColumn::FileRowNumber)
    .register(&conn)
    .unwrap_err();
    assert!(error.message.contains("requires projection pushdown"), "{error}");
    Ok(())
}

#[test]
fn test_table_function_stability_property() -> Result<()> {
    let env = Environment::new()?;
    let conn = env.open(StorageLocation::InMemory)?.connect()?;
    let (scan, _columns) = plan_scan();
    TableFunctionBuilder::new(
        "stable_scan",
        SignatureBuilder::new(),
        PlanFunction { fail_to_string: false },
        DataSourceBuilder::new(scan).with_init_global(),
    )
    .set_property(TableFunctionProperty::Stability(
        FunctionPropertyStability::ConsistentWithinQuery,
    ))
    .register(&conn)?;
    assert_eq!(
        query_column_strings(&conn, "SELECT x::VARCHAR FROM stable_scan()", 0)?,
        ["0", "10", "20"]
    );
    Ok(())
}

#[test]
fn test_column_index_from_raw() -> Result<()> {
    assert_eq!(ColumnIndex::from_raw(3)?, ColumnIndex::Declared(3));
    assert_eq!(ColumnIndex::from_raw(3)?.declared(), Some(3));
    let virtual_column = ColumnIndex::from_raw(1 << 63)?;
    assert_eq!(virtual_column, ColumnIndex::Virtual(TableVirtualColumn::FileRowNumber));
    assert_eq!(virtual_column.declared(), None);
    assert!(ColumnIndex::from_raw((1 << 63) + 1).is_err());
    Ok(())
}

/// Checks each offered filter against BIGINT statistics `(min, max, has_null)`, recording the outcomes.
struct StatsCheckFunction {
    ranges: Vec<(i64, i64, bool)>,
    outcomes: Arc<Mutex<Vec<crate::expression::FilterPropagateResult>>>,
}

impl TableFunctionCallbacks for StatsCheckFunction {
    type BindData = PlanBindData;

    fn bind(
        &self,
        context: &Context,
        arguments: BindArguments<'_>,
        bind_handle: BindFunctionHandle<'_>,
    ) -> Result<Self::BindData> {
        PlanFunction { fail_to_string: false }.bind(context, arguments, bind_handle)
    }
}

impl TableFilterPushdownCallbacks for StatsCheckFunction {
    fn pushdown_filter(
        &self,
        context: &Context,
        _bind_data: &Self::BindData,
        pushdown_data: PushdownData<'_>,
    ) -> Result<()> {
        let filter = pushdown_data.filter(0)?;
        let mut outcomes = self.outcomes.lock().unwrap();
        for &(min, max, has_null) in &self.ranges {
            let mut stats = crate::stats::Stats::new(context, &i64::logical_type(context)?)?;
            let bounds = crate::connection::FFILink::create_value(
                context,
                crate::value::ValueInput::Struct {
                    names: &["min", "max", "has_null"],
                    children: &[min.value(context)?, max.value(context)?, has_null.value(context)?],
                },
            )?;
            stats.set_value(&bounds)?;
            outcomes.push(filter.stats(context, &stats)?);
        }
        Ok(())
    }
}

#[test]
fn test_filter_checked_against_stats() -> Result<()> {
    use crate::expression::FilterPropagateResult::*;

    let env = Environment::new()?;
    let conn = env.open(StorageLocation::InMemory)?.connect()?;
    let outcomes = Arc::new(Mutex::new(Vec::new()));
    let (scan, _columns) = plan_scan();
    TableFunctionBuilder::new(
        "stats_checked",
        SignatureBuilder::new(),
        StatsCheckFunction {
            ranges: vec![
                (0, 3, false),
                (10, 20, false),
                (0, 10, false),
                (0, 3, true),
                (10, 20, true),
            ],
            outcomes: outcomes.clone(),
        },
        DataSourceBuilder::new(scan).with_init_global(),
    )
    .with_filter_pushdown()
    .register(&conn)?;

    // The filter is not accepted, so DuckDB still applies it to the rows.
    assert_eq!(
        query_column_strings(&conn, "SELECT x::VARCHAR FROM stats_checked() WHERE x > 5", 0)?,
        ["10", "20"]
    );
    // With NULLs possible a comparison only prunes when it is false for every value.
    let outcomes = outcomes.lock().unwrap();
    assert_eq!(
        &outcomes[..5],
        [
            AlwaysFalse,
            AlwaysTrue,
            NoPruningPossible,
            AlwaysFalse,
            NoPruningPossible
        ]
    );
    Ok(())
}
