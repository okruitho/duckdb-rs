use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use crate::{
    DuckDBType, Parameters,
    bind_arguments::BindArguments,
    cast::{CastBindCallbacks, CastFunctionBuilder, CastFunctionCallbacks, CastInitCallbacks},
    connection::{Connection, Context},
    custom_type,
    environment::{Environment, StorageLocation},
    vector::Vector,
};

#[derive(Default)]
struct CastToFloat {
    offset: f32,
    casts: Arc<AtomicUsize>,
    try_casts: Arc<AtomicUsize>,
}

impl CastToFloat {
    /// Converts the rows that parse and returns the first input that does not.
    fn convert(&self, input: Vector<'_, String>, mut output: Vector<'_, f32>) -> crate::Result<Option<String>> {
        let reader = input.reader()?;
        let mut writer = output.writer()?;
        let mut failure = None;
        for i in 0..reader.len() {
            match reader.get(i)? {
                Some(text) => match text.parse::<f32>() {
                    Ok(value) => writer.set(i, &(value + self.offset))?,
                    Err(_) => {
                        writer.set_null(i)?;
                        failure.get_or_insert_with(|| text.to_string());
                    }
                },
                None => writer.set_null(i)?,
            }
        }
        Ok(failure)
    }
}

impl CastFunctionCallbacks for CastToFloat {
    type InputType = String;
    type OutputType = f32;
    type BindData = ();
    type InitData = ();

    fn cast(
        &self,
        _context: &Context,
        _bind_data: Option<&()>,
        _init_data: Option<&mut ()>,
        input: Vector<'_, String>,
        output: Vector<'_, f32>,
    ) -> crate::Result<()> {
        self.casts.fetch_add(1, Ordering::Relaxed);
        match self.convert(input, output)? {
            Some(text) => Err(crate::Error::invalid_input(format!("invalid temperature '{text}'"))),
            None => Ok(()),
        }
    }

    fn try_cast(
        &self,
        _context: &Context,
        _bind_data: Option<&()>,
        _init_data: Option<&mut ()>,
        input: Vector<'_, String>,
        output: Vector<'_, f32>,
    ) -> crate::Result<()> {
        self.try_casts.fetch_add(1, Ordering::Relaxed);
        match self.convert(input, output)? {
            Some(text) => Err(crate::Error::invalid_input(format!("invalid temperature '{text}'"))),
            None => Ok(()),
        }
    }
}

fn register_temperature(conn: &Connection, implementation: CastToFloat) -> crate::Result<()> {
    custom_type::CustomType::new("TEMPERATURE", f32::logical_type(conn)?).register(conn)?;
    CastFunctionBuilder::new(
        "text_to_temperature",
        String::logical_type(conn)?,
        f32::logical_type(conn)?.with_alias(conn, "TEMPERATURE")?,
        implementation,
    )
    .register(conn)
}

fn query_strings(conn: &Connection, sql: &str) -> crate::Result<Vec<Option<String>>> {
    let mut result = conn.query(sql, Parameters::None)?;
    let mut rows = Vec::new();
    while let Some(chunk) = result.next_chunk()? {
        let vector = chunk.get_vector_at::<String>(0)?;
        let reader = vector.reader()?;
        for i in 0..reader.len() {
            rows.push(reader.get(i)?.map(str::to_string));
        }
    }
    Ok(rows)
}

fn strings<const N: usize>(rows: [Option<&str>; N]) -> Vec<Option<String>> {
    rows.into_iter().map(|row| row.map(str::to_string)).collect()
}

#[test]
fn test_cast_accepts_derived_struct_layout() -> crate::Result<()> {
    #[derive(Debug, crate::AsDuckDB)]
    #[duckdb(reader)]
    struct Derived {
        value: Option<i32>,
    }

    let env = Environment::new()?;
    let conn = env.open(StorageLocation::InMemory)?.connect()?;
    super::validate_cast_type::<Derived>(&Derived::logical_type(&conn)?)?;
    let chunk = conn
        .query("SELECT {'value': 42}", Parameters::None)?
        .next_chunk()?
        .unwrap();
    assert_eq!(
        crate::vector::RowReader::get(&chunk.get_vector_at::<Derived>(0)?.row_reader()?, 0)?
            .unwrap()
            .value,
        Some(&42)
    );
    let chunk = conn
        .query("SELECT {'value': 'wrong'}", Parameters::None)?
        .next_chunk()?
        .unwrap();
    assert!(chunk.get_vector_at::<Derived>(0).is_err());
    Ok(())
}

#[test]
fn test_cast_rejects_mismatched_types() -> crate::Result<()> {
    let env = Environment::new()?;
    let conn = env.open(StorageLocation::InMemory)?.connect()?;
    for (source, target) in [
        (i32::logical_type(&conn)?, f32::logical_type(&conn)?),
        (String::logical_type(&conn)?, i32::logical_type(&conn)?),
    ] {
        let error = CastFunctionBuilder::new("mismatched", source, target, CastToFloat::default())
            .register(&conn)
            .unwrap_err();
        assert!(error.message.contains("Cast vector type"), "{error}");
    }
    Ok(())
}

#[test]
fn test_cast_implicit_cost() -> crate::Result<()> {
    let env = Environment::new()?;
    for cost in [None, Some(0)] {
        let conn = env.open(StorageLocation::InMemory)?.connect()?;
        custom_type::CustomType::new("TEMPERATURE", f32::logical_type(&conn)?).register(&conn)?;
        let builder = CastFunctionBuilder::new(
            "text_to_temperature",
            String::logical_type(&conn)?,
            f32::logical_type(&conn)?.with_alias(&conn, "TEMPERATURE")?,
            CastToFloat::default(),
        );
        let builder = match cost {
            Some(cost) => builder.implicit_cast_cost(cost),
            None => builder,
        };
        builder.register(&conn)?;
        let mut result = conn.query(
            "SELECT can_cast_implicitly(NULL::VARCHAR, NULL::TEMPERATURE)",
            Parameters::None,
        )?;
        let chunk = result.next_chunk()?.expect("implicit cast query returns one row");
        assert_eq!(chunk.get_vector_at::<bool>(0)?.reader()?.get(0)?, Some(&cost.is_some()));
    }
    Ok(())
}

#[test]
fn test_cast_function() -> crate::Result<()> {
    let env = Environment::new()?;
    let conn = env.open(StorageLocation::InMemory)?.connect()?;
    let implementation = CastToFloat {
        offset: 10.0,
        ..Default::default()
    };
    let (casts, try_casts) = (implementation.casts.clone(), implementation.try_casts.clone());
    register_temperature(&conn, implementation)?;

    {
        let mut result = conn.query(
            "SELECT CAST(x as TEMPERATURE) FROM VALUES ('32'), (NULL) as t(x)",
            Parameters::None,
        )?;
        let chunk = result.next_chunk()?.expect("cast query returns rows");
        let vector = chunk.get_vector_at::<f32>(0)?;
        let reader = vector.reader()?;
        assert_eq!(reader.get(0)?, Some(&42.0));
        assert_eq!(reader.get(1)?, None);
    }
    assert_eq!(
        (casts.load(Ordering::Relaxed), try_casts.load(Ordering::Relaxed)),
        (1, 0)
    );

    let rows = query_strings(
        &conn,
        "SELECT TRY_CAST(x AS TEMPERATURE)::VARCHAR FROM VALUES ('32'), (NULL) t(x)",
    )?;
    assert_eq!(rows, strings([Some("42.0"), None]));
    assert_eq!(
        (casts.load(Ordering::Relaxed), try_casts.load(Ordering::Relaxed)),
        (1, 1)
    );
    Ok(())
}

struct Shout;

impl Shout {
    fn convert(input: Vector<'_, String>, mut output: Vector<'_, String>) -> crate::Result<()> {
        assert_eq!(input.len(), output.len());
        let reader = input.reader()?;
        let mut writer = output.writer()?;
        for i in 0..reader.len() {
            match reader.get(i)? {
                Some(value) => writer.set(i, &value.to_uppercase())?,
                None => writer.set_null(i)?,
            }
        }
        Ok(())
    }
}

impl CastFunctionCallbacks for Shout {
    type InputType = String;
    type OutputType = String;
    type BindData = ();
    type InitData = ();

    fn cast(
        &self,
        _context: &Context,
        _bind_data: Option<&()>,
        _init_data: Option<&mut ()>,
        input: Vector<'_, String>,
        output: Vector<'_, String>,
    ) -> crate::Result<()> {
        Self::convert(input, output)
    }

    fn try_cast(
        &self,
        _context: &Context,
        _bind_data: Option<&()>,
        _init_data: Option<&mut ()>,
        input: Vector<'_, String>,
        output: Vector<'_, String>,
    ) -> crate::Result<()> {
        Self::convert(input, output)
    }
}

#[test]
fn test_cast_function_nested() -> crate::Result<()> {
    let env = Environment::new()?;
    let conn = env.open(StorageLocation::InMemory)?.connect()?;

    register_temperature(
        &conn,
        CastToFloat {
            offset: 10.0,
            ..Default::default()
        },
    )?;
    custom_type::CustomType::new("SHOUT", String::logical_type(&conn)?).register(&conn)?;
    CastFunctionBuilder::new(
        "shout",
        String::logical_type(&conn)?,
        String::logical_type(&conn)?.with_alias(&conn, "SHOUT")?,
        Shout,
    )
    .register(&conn)?;

    for (sql, expected) in [
        ("SELECT '[32,33]'::TEMPERATURE[]", "[42.0, 43.0]"),
        ("SELECT ['32', NULL]::TEMPERATURE[]", "[42.0, NULL]"),
        ("SELECT '{a: 32}'::STRUCT(a TEMPERATURE)", "{'a': 42.0}"),
        ("SELECT '[32,33]'::TEMPERATURE[2]", "[42.0, 43.0]"),
        ("SELECT '{1=32}'::MAP(INTEGER, TEMPERATURE)", "{1=42.0}"),
        ("SELECT '[ab,cd]'::SHOUT[]", "[AB, CD]"),
        ("SELECT '{a: ab}'::STRUCT(a SHOUT)", "{'a': AB}"),
        ("SELECT '[ab,cd]'::SHOUT[2]", "[AB, CD]"),
        ("SELECT '{ab=cd}'::MAP(VARCHAR, SHOUT)", "{ab=CD}"),
    ] {
        let sql = format!("SELECT ({sql})::VARCHAR");
        assert_eq!(query_strings(&conn, &sql)?, [Some(expected.to_string())], "{sql}");
    }

    let rows = query_strings(
        &conn,
        "SELECT x::SHOUT[]::VARCHAR FROM VALUES ('[a,b]'), (NULL), ('[]'), ('[c]') t(x)",
    )?;
    assert_eq!(rows, strings([Some("[A, B]"), None, Some("[]"), Some("[C]")]));
    Ok(())
}

#[test]
fn test_try_cast_failed_rows_are_null() -> crate::Result<()> {
    let env = Environment::new()?;
    let conn = env.open(StorageLocation::InMemory)?.connect()?;
    register_temperature(&conn, CastToFloat::default())?;

    let rows = query_strings(
        &conn,
        "SELECT TRY_CAST(x AS TEMPERATURE)::VARCHAR FROM VALUES ('32'), ('bad'), (NULL), ('33') t(x)",
    )?;
    assert_eq!(rows, strings([Some("32.0"), None, None, Some("33.0")]));

    let rows = query_strings(&conn, "SELECT TRY_CAST('[32,bad]' AS TEMPERATURE[])::VARCHAR")?;
    assert_eq!(rows, strings([Some("[32.0, NULL]")]));

    let error = query_strings(&conn, "SELECT CAST(x AS TEMPERATURE) FROM VALUES ('bad') t(x)").unwrap_err();
    assert!(error.message.contains("invalid temperature 'bad'"), "{error}");
    Ok(())
}

/// Stops at the first row that does not parse, by returning an error or panicking.
struct StopEarly {
    panic: bool,
}

impl CastFunctionCallbacks for StopEarly {
    type InputType = String;
    type OutputType = f32;
    type BindData = ();
    type InitData = ();

    fn cast(
        &self,
        context: &Context,
        _bind_data: Option<&()>,
        _init_data: Option<&mut ()>,
        input: Vector<'_, String>,
        output: Vector<'_, f32>,
    ) -> crate::Result<()> {
        self.try_cast(context, None, None, input, output)
    }

    fn try_cast(
        &self,
        _context: &Context,
        _bind_data: Option<&()>,
        _init_data: Option<&mut ()>,
        input: Vector<'_, String>,
        mut output: Vector<'_, f32>,
    ) -> crate::Result<()> {
        let reader = input.reader()?;
        let mut writer = output.writer()?;
        for i in 0..reader.len() {
            match reader.get(i)?.map(str::parse::<f32>) {
                Some(Ok(value)) => writer.set(i, &value)?,
                Some(Err(_)) if self.panic => panic!("invalid temperature"),
                Some(Err(_)) => return Err(crate::Error::invalid_input("invalid temperature")),
                None => writer.set_null(i)?,
            }
        }
        Ok(())
    }
}

#[test]
fn test_try_cast_unwritten_rows_are_null() -> crate::Result<()> {
    let env = Environment::new()?;
    for panic in [false, true] {
        let conn = env.open(StorageLocation::InMemory)?.connect()?;
        custom_type::CustomType::new("TEMPERATURE", f32::logical_type(&conn)?).register(&conn)?;
        CastFunctionBuilder::new(
            "text_to_temperature",
            String::logical_type(&conn)?,
            f32::logical_type(&conn)?.with_alias(&conn, "TEMPERATURE")?,
            StopEarly { panic },
        )
        .register(&conn)?;

        let rows = query_strings(
            &conn,
            "SELECT TRY_CAST(x AS TEMPERATURE)::VARCHAR FROM VALUES ('32'), ('bad'), ('33') t(x)",
        )?;
        assert_eq!(rows, strings([Some("32.0"), None, None]), "panic: {panic}");

        let rows = query_strings(&conn, "SELECT TRY_CAST('[32,bad,33]' AS TEMPERATURE[])::VARCHAR")?;
        assert_eq!(rows, strings([Some("[32.0, NULL, NULL]")]), "panic: {panic}");
    }
    Ok(())
}

/// Adds the bind data to each value and counts the batches each worker ran in its init data.
#[derive(Default)]
struct Lifecycle {
    bind: bool,
    init: bool,
    binds: Arc<AtomicUsize>,
    inits: Arc<AtomicUsize>,
}

impl Lifecycle {
    fn convert(
        &self,
        bind_data: Option<&f32>,
        init_data: Option<&mut usize>,
        input: Vector<'_, String>,
        mut output: Vector<'_, f32>,
    ) -> crate::Result<()> {
        assert_eq!(bind_data.is_some(), self.bind);
        assert_eq!(init_data.is_some(), self.init);
        if let Some(batches) = init_data {
            *batches += 1;
        }
        let offset = bind_data.copied().unwrap_or_default();
        let reader = input.reader()?;
        let mut writer = output.writer()?;
        for i in 0..reader.len() {
            match reader.get(i)?.map(str::parse::<f32>) {
                Some(Ok(value)) => writer.set(i, &(value + offset))?,
                _ => writer.set_null(i)?,
            }
        }
        Ok(())
    }
}

impl CastFunctionCallbacks for Lifecycle {
    type InputType = String;
    type OutputType = f32;
    type BindData = f32;
    type InitData = usize;

    fn cast(
        &self,
        _context: &Context,
        bind_data: Option<&f32>,
        init_data: Option<&mut usize>,
        input: Vector<'_, String>,
        output: Vector<'_, f32>,
    ) -> crate::Result<()> {
        self.convert(bind_data, init_data, input, output)
    }

    fn try_cast(
        &self,
        _context: &Context,
        bind_data: Option<&f32>,
        init_data: Option<&mut usize>,
        input: Vector<'_, String>,
        output: Vector<'_, f32>,
    ) -> crate::Result<()> {
        self.convert(bind_data, init_data, input, output)
    }
}

impl CastBindCallbacks for Lifecycle {
    fn bind(&self, context: &Context, arguments: BindArguments<'_>) -> crate::Result<f32> {
        assert!(self.bind);
        assert_eq!(arguments.len()?, 1);
        assert_eq!(arguments.arg(0)?.logical_type()?, String::logical_type(context)?);
        self.binds.fetch_add(1, Ordering::Relaxed);
        Ok(10.0)
    }
}

impl CastInitCallbacks for Lifecycle {
    fn init(&self, _context: &Context, bind_data: Option<&f32>) -> crate::Result<usize> {
        assert!(self.init);
        assert_eq!(bind_data, self.bind.then_some(&10.0));
        self.inits.fetch_add(1, Ordering::Relaxed);
        Ok(0)
    }
}

#[test]
fn test_cast_optional_bind_and_init() -> crate::Result<()> {
    let env = Environment::new()?;
    for (bind, init) in [(false, false), (true, false), (false, true), (true, true)] {
        let conn = env.open(StorageLocation::InMemory)?.connect()?;
        custom_type::CustomType::new("TEMPERATURE", f32::logical_type(&conn)?).register(&conn)?;
        let lifecycle = Lifecycle {
            bind,
            init,
            ..Default::default()
        };
        let (binds, inits) = (lifecycle.binds.clone(), lifecycle.inits.clone());
        let mut builder = CastFunctionBuilder::new(
            "text_to_temperature",
            String::logical_type(&conn)?,
            f32::logical_type(&conn)?.with_alias(&conn, "TEMPERATURE")?,
            lifecycle,
        );
        if bind {
            builder = builder.with_bind();
        }
        if init {
            builder = builder.with_init();
        }
        builder.register(&conn)?;

        let expected = if bind { ["42", "43"] } else { ["32", "33"] }.map(|value| Some(format!("{value}.0")));
        for function in ["CAST", "TRY_CAST"] {
            let sql = format!("SELECT {function}(x AS TEMPERATURE)::VARCHAR FROM VALUES ('32'), ('33') t(x)");
            assert_eq!(
                query_strings(&conn, &sql)?,
                expected,
                "{sql}, bind: {bind}, init: {init}"
            );
        }
        // Binding a cast binds both of its functions.
        let binds = binds.load(Ordering::Relaxed);
        assert!(
            if bind { binds >= 4 && binds % 2 == 0 } else { binds == 0 },
            "binds: {binds}"
        );
        let inits = inits.load(Ordering::Relaxed);
        assert!(if init { inits >= 2 } else { inits == 0 }, "inits: {inits}");
    }
    Ok(())
}
