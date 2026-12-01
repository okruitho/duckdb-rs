use std::{
    num::NonZeroUsize,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering},
    },
};

use crate::{
    DuckDBType, Parameters, Result,
    bind_arguments::BindArguments,
    connection::{Connection, Context, SettingScope},
    copy_function::{CopyFromBindInfo, CopyFromFunctionCallbacks, CopyFunctionBuilder},
    data_chunk::DataChunk,
    data_source::{
        DataSourceBuilder, DataSourceCallbacks, DataSourceClaimBatchCallbacks, DataSourceExecResult,
        DataSourceInitGlobalCallbacks, DataSourceInitLocalCallbacks, DataSourcePartitionDataCallbacks, ExecInfo,
        InitGlobalInfo, InitLocalInfo, PartitionDataInfo,
    },
    environment::{Environment, StorageLocation},
    error::Error,
    signature::{FunctionParameter, SignatureBuilder},
    table_function::{BindFunctionHandle, TableFunctionBuilder, TableFunctionCallbacks},
};

/// Binds one BIGINT column `i` and no bind data.
struct OneColumn;

impl TableFunctionCallbacks for OneColumn {
    type BindData = ();

    fn bind(&self, context: &Context, _: BindArguments<'_>, bind_handle: BindFunctionHandle<'_>) -> Result<()> {
        bind_handle.add_result_column("i", &i64::logical_type(context)?)
    }
}

fn connect() -> Result<(Environment, Connection)> {
    let env = Environment::new()?;
    let conn = env.open(StorageLocation::InMemory)?.connect()?;
    Ok((env, conn))
}

fn register<S: DataSourceCallbacks<BindData = ()>>(
    conn: &Connection,
    name: &str,
    source: DataSourceBuilder<S>,
) -> Result<()> {
    TableFunctionBuilder::new(name, SignatureBuilder::new(), OneColumn, source).register(conn)
}

fn query_i64(conn: &Connection, sql: &str) -> Result<Vec<i64>> {
    let mut result = conn.query(sql, Parameters::None)?;
    let mut values = Vec::new();
    while let Some(chunk) = result.next_chunk()? {
        values.extend(
            chunk
                .get_vector_at::<i64>(0)?
                .reader()?
                .iter()
                .map(|value| *value.unwrap()),
        );
    }
    Ok(values)
}

fn write_rows(output: &mut DataChunk<'_>, rows: impl IntoIterator<Item = i64>) -> Result<()> {
    let rows: Vec<_> = rows.into_iter().collect();
    let mut vector = output.get_vector_at_mut::<i64>(0)?;
    vector.set_size(rows.len())?;
    for (row, value) in rows.into_iter().enumerate() {
        vector.writer()?.set(row, &value)?;
    }
    Ok(())
}

/// Counts how many times it is dropped, to check that tasks release their closure.
struct DropToken(Arc<AtomicUsize>);

impl Drop for DropToken {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

#[test]
fn test_exec_result_finished_ends_claiming() -> Result<()> {
    struct FinishEarly {
        claims: Arc<AtomicUsize>,
        finish: bool,
    }

    impl DataSourceCallbacks for FinishEarly {
        type BindData = ();
        type GlobalState = AtomicUsize;
        type LocalState = Option<i64>;

        fn exec(
            &self,
            _: &Context,
            _: &(),
            local_state: Option<&mut Option<i64>>,
            _: Option<&AtomicUsize>,
            output: &mut DataChunk<'_>,
            exec_info: ExecInfo<'_>,
        ) -> Result<()> {
            match local_state.unwrap().take() {
                Some(batch) => write_rows(output, std::iter::once(batch)),
                None if self.finish => exec_info.set_result(DataSourceExecResult::Finished),
                None => Ok(()),
            }
        }
    }

    impl DataSourceInitGlobalCallbacks for FinishEarly {
        fn init_global(&self, _: &Context, _: &(), _: InitGlobalInfo<'_>) -> Result<AtomicUsize> {
            Ok(AtomicUsize::new(0))
        }
    }

    impl DataSourceInitLocalCallbacks for FinishEarly {
        fn init_local(
            &self,
            _: &Context,
            _: &(),
            _: Option<&AtomicUsize>,
            _: InitLocalInfo<'_>,
        ) -> Result<Option<i64>> {
            Ok(None)
        }
    }

    impl DataSourceClaimBatchCallbacks for FinishEarly {
        fn claim_batch(
            &self,
            _: &Context,
            _: &(),
            local_state: Option<&mut Option<i64>>,
            global_state: Option<&AtomicUsize>,
        ) -> Result<bool> {
            self.claims.fetch_add(1, Ordering::SeqCst);
            let batch = global_state.unwrap().fetch_add(1, Ordering::SeqCst);
            if batch >= 10 {
                return Ok(false);
            }
            *local_state.unwrap() = Some(batch as i64);
            Ok(true)
        }
    }

    let (_env, conn) = connect()?;
    for (name, finish, rows, claims) in [
        ("implicit", false, (0..10).collect(), 11),
        ("finished", true, vec![0], 1),
    ] {
        let counter = Arc::new(AtomicUsize::new(0));
        let source = FinishEarly {
            claims: counter.clone(),
            finish,
        };
        let source = DataSourceBuilder::new(source)
            .with_init_global()
            .with_init_local()
            .with_claim_batch();
        register(&conn, name, source)?;

        assert_eq!(query_i64(&conn, &format!("SELECT i FROM {name}() ORDER BY i"))?, rows);
        assert_eq!(counter.load(Ordering::SeqCst), claims, "{name}");
    }
    Ok(())
}

#[test]
fn test_exec_result_must_fit_the_chunk() -> Result<()> {
    struct Mismatch(DataSourceExecResult, i64);

    impl DataSourceCallbacks for Mismatch {
        type BindData = ();
        type GlobalState = ();
        type LocalState = ();

        fn exec(
            &self,
            _: &Context,
            _: &(),
            _: Option<&mut ()>,
            _: Option<&()>,
            output: &mut DataChunk<'_>,
            exec_info: ExecInfo<'_>,
        ) -> Result<()> {
            write_rows(output, 0..self.1)?;
            exec_info.set_result(self.0)
        }
    }

    let (_env, conn) = connect()?;
    for (name, result, rows, message) in [
        (
            "more_output_without_rows",
            DataSourceExecResult::HaveMoreOutput,
            0,
            "has more output, but produced no rows",
        ),
        (
            "finished_with_rows",
            DataSourceExecResult::Finished,
            1,
            "is finished, but produced rows",
        ),
        (
            "blocked_with_rows",
            DataSourceExecResult::Blocked,
            1,
            "is blocked, but produced rows",
        ),
        (
            "blocked_without_task",
            DataSourceExecResult::Blocked,
            0,
            "is blocked, but added no task",
        ),
    ] {
        register(&conn, name, DataSourceBuilder::new(Mismatch(result, rows)))?;
        let error = query_i64(&conn, &format!("SELECT i FROM {name}()")).unwrap_err();
        assert_eq!(error.code, crate::error::DuckDBError::InputInvalid, "{error}");
        assert!(error.message.contains(message), "{error}");
    }
    Ok(())
}

#[test]
fn test_exec_add_task() -> Result<()> {
    struct Scan {
        phase: AtomicUsize,
        value: Arc<AtomicI64>,
    }

    struct ReadAhead {
        drops: Arc<AtomicUsize>,
    }

    impl DataSourceCallbacks for ReadAhead {
        type BindData = ();
        type GlobalState = Scan;
        type LocalState = ();

        fn exec(
            &self,
            _: &Context,
            _: &(),
            _: Option<&mut ()>,
            global_state: Option<&Scan>,
            output: &mut DataChunk<'_>,
            exec_info: ExecInfo<'_>,
        ) -> Result<()> {
            let scan = global_state.unwrap();
            match scan.phase.fetch_add(1, Ordering::SeqCst) {
                0 => {
                    let (value, token) = (scan.value.clone(), DropToken(self.drops.clone()));
                    exec_info.add_task(move || {
                        let _token = token;
                        value.store(42, Ordering::SeqCst);
                        Ok(())
                    })
                }
                1 => write_rows(output, std::iter::once(scan.value.load(Ordering::SeqCst))),
                _ => Ok(()),
            }
        }
    }

    impl DataSourceInitGlobalCallbacks for ReadAhead {
        fn init_global(&self, _: &Context, _: &(), _: InitGlobalInfo<'_>) -> Result<Scan> {
            Ok(Scan {
                phase: AtomicUsize::new(0),
                value: Arc::new(AtomicI64::new(0)),
            })
        }
    }

    let (_env, conn) = connect()?;
    let drops = Arc::new(AtomicUsize::new(0));
    let source = ReadAhead { drops: drops.clone() };
    register(&conn, "read_ahead", DataSourceBuilder::new(source).with_init_global())?;

    assert_eq!(query_i64(&conn, "SELECT i FROM read_ahead()")?, [42]);
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    Ok(())
}

#[test]
fn test_exec_yield_now() -> Result<()> {
    const YIELDS: usize = 3;

    struct Yielding {
        exec_calls: Arc<AtomicUsize>,
    }

    impl DataSourceCallbacks for Yielding {
        type BindData = ();
        type GlobalState = ();
        type LocalState = ();

        fn exec(
            &self,
            _: &Context,
            _: &(),
            _: Option<&mut ()>,
            _: Option<&()>,
            output: &mut DataChunk<'_>,
            exec_info: ExecInfo<'_>,
        ) -> Result<()> {
            let call = self.exec_calls.fetch_add(1, Ordering::SeqCst);
            match call {
                0..YIELDS => exec_info.yield_now(),
                YIELDS => write_rows(output, std::iter::once(call as i64)),
                _ => Ok(()),
            }
        }
    }

    let (_env, conn) = connect()?;
    let exec_calls = Arc::new(AtomicUsize::new(0));
    let source = Yielding {
        exec_calls: exec_calls.clone(),
    };
    register(&conn, "yielding", DataSourceBuilder::new(source))?;

    assert_eq!(query_i64(&conn, "SELECT i FROM yielding()")?, [YIELDS as i64]);
    assert_eq!(exec_calls.load(Ordering::SeqCst), YIELDS + 2);
    Ok(())
}

#[test]
fn test_exec_task_failure() -> Result<()> {
    struct FailingTask {
        panic: bool,
    }

    impl DataSourceCallbacks for FailingTask {
        type BindData = ();
        type GlobalState = ();
        type LocalState = ();

        fn exec(
            &self,
            _: &Context,
            _: &(),
            _: Option<&mut ()>,
            _: Option<&()>,
            _: &mut DataChunk<'_>,
            exec_info: ExecInfo<'_>,
        ) -> Result<()> {
            if self.panic {
                exec_info.add_task(|| panic!("task panicked"))
            } else {
                exec_info.add_task(|| Err(Error::invalid_input("task failed")))
            }
        }
    }

    let (_env, conn) = connect()?;
    for (name, panic, message) in [
        ("task_error", false, "task failed"),
        ("task_panic", true, "Panic occurred: task panicked"),
    ] {
        register(&conn, name, DataSourceBuilder::new(FailingTask { panic }))?;
        let error = query_i64(&conn, &format!("SELECT i FROM {name}()")).unwrap_err();
        assert!(error.message.contains(message), "{error}");
    }
    Ok(())
}

#[test]
fn test_partition_data_orders_parallel_batches() -> Result<()> {
    const BATCHES: usize = 64;
    const ROWS_PER_BATCH: usize = 100;

    struct OrderedBatches {
        partition_data_calls: Arc<AtomicUsize>,
    }

    impl DataSourceCallbacks for OrderedBatches {
        type BindData = ();
        type GlobalState = AtomicUsize;
        type LocalState = usize;

        fn exec(
            &self,
            _: &Context,
            _: &(),
            local_state: Option<&mut usize>,
            global_state: Option<&AtomicUsize>,
            output: &mut DataChunk<'_>,
            _: ExecInfo<'_>,
        ) -> Result<()> {
            let batch = global_state.unwrap().fetch_add(1, Ordering::SeqCst);
            if batch >= BATCHES {
                return Ok(());
            }
            *local_state.unwrap() = batch;
            let start = (batch * ROWS_PER_BATCH) as i64;
            write_rows(output, start..start + ROWS_PER_BATCH as i64)
        }
    }

    impl DataSourceInitGlobalCallbacks for OrderedBatches {
        fn init_global(&self, _: &Context, _: &(), info: InitGlobalInfo<'_>) -> Result<AtomicUsize> {
            info.set_max_threads(NonZeroUsize::new(4).unwrap())?;
            Ok(AtomicUsize::new(0))
        }
    }

    impl DataSourceInitLocalCallbacks for OrderedBatches {
        fn init_local(&self, _: &Context, _: &(), _: Option<&AtomicUsize>, _: InitLocalInfo<'_>) -> Result<usize> {
            Ok(0)
        }
    }

    impl DataSourcePartitionDataCallbacks for OrderedBatches {
        fn partition_data(
            &self,
            _: &Context,
            _: &(),
            local_state: Option<&mut usize>,
            _: Option<&AtomicUsize>,
            partition_data: PartitionDataInfo<'_>,
        ) -> Result<usize> {
            self.partition_data_calls.fetch_add(1, Ordering::SeqCst);
            assert!(!partition_data.requires_partition_columns()?);
            Ok(*local_state.unwrap())
        }
    }

    let (_env, conn) = connect()?;
    conn.config()?.set_text("threads", "4", SettingScope::Default)?;
    let partition_data_calls = Arc::new(AtomicUsize::new(0));
    let source = OrderedBatches {
        partition_data_calls: partition_data_calls.clone(),
    };
    let source = DataSourceBuilder::new(source)
        .with_init_global()
        .with_init_local()
        .with_partition_data();
    register(&conn, "ordered_batches", source)?;

    let rows = query_i64(&conn, "SELECT i FROM ordered_batches()")?;
    assert_eq!(rows, (0..(BATCHES * ROWS_PER_BATCH) as i64).collect::<Vec<_>>());
    assert!(partition_data_calls.load(Ordering::SeqCst) > 0);
    Ok(())
}

#[test]
fn test_one_source_for_table_function_and_copy_from() -> Result<()> {
    /// Produces `0..n` for bind data `n`, whoever bound it.
    struct Count;

    impl DataSourceCallbacks for Count {
        type BindData = usize;
        type GlobalState = AtomicBool;
        type LocalState = ();

        fn exec(
            &self,
            _: &Context,
            rows: &usize,
            _: Option<&mut ()>,
            done: Option<&AtomicBool>,
            output: &mut DataChunk<'_>,
            _: ExecInfo<'_>,
        ) -> Result<()> {
            if done.unwrap().swap(true, Ordering::SeqCst) {
                return Ok(());
            }
            write_rows(output, 0..*rows as i64)
        }
    }

    impl DataSourceInitGlobalCallbacks for Count {
        fn init_global(&self, _: &Context, _: &usize, _: InitGlobalInfo<'_>) -> Result<AtomicBool> {
            Ok(AtomicBool::new(false))
        }
    }

    struct CountFunction;

    impl TableFunctionCallbacks for CountFunction {
        type BindData = usize;

        fn bind(&self, context: &Context, arguments: BindArguments<'_>, bind: BindFunctionHandle<'_>) -> Result<usize> {
            bind.add_result_column("i", &i64::logical_type(context)?)?;
            Ok(arguments.arg(0)?.resolved_value::<i32>()?.flatten().unwrap() as usize)
        }
    }

    struct CountFormat;

    impl CopyFromFunctionCallbacks for CountFormat {
        type BindData = usize;

        fn bind(&self, _: &Context, _: &str, _: &CopyFromBindInfo) -> Result<usize> {
            Ok(3)
        }
    }

    let (_env, conn) = connect()?;
    TableFunctionBuilder::new(
        "count_rows",
        SignatureBuilder::new().param(FunctionParameter::new::<i32>("rows")),
        CountFunction,
        DataSourceBuilder::new(Count).with_init_global(),
    )
    .register(&conn)?;
    CopyFunctionBuilder::new("count_rows", CountFormat)
        .register_from(&conn, DataSourceBuilder::new(Count).with_init_global())?;

    assert_eq!(query_i64(&conn, "SELECT i FROM count_rows(5)")?, [0, 1, 2, 3, 4]);
    conn.execute("CREATE TABLE t(i BIGINT)", Parameters::None)?;
    conn.execute("COPY t FROM 'unused' (FORMAT count_rows)", Parameters::None)?;
    assert_eq!(query_i64(&conn, "SELECT i FROM t ORDER BY i")?, [0, 1, 2]);
    Ok(())
}
