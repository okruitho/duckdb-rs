# duckdb-neo versus the C++ API: report

Branch `performance-fuzz`, based on `aggregate-performance-feedback` (`ce71c37`) plus a snapshot of its
uncommitted work at the time (`3e3e95e`).

## Summary

- A benchmark suite (`benches/versus`, driver `scripts/neo_versus.py`) now runs the same user-defined
  functions written on duckdb-neo and on DuckDB's C++ API over the v2 C API, against the same
  `libduckdb.so` (v2.0.1), through the same SQL. It holds 9 families, about 60 functions, casts and COPY formats, 286 cases
  and 1,091 jobs (a case at one row count), each cross-checked between the two languages.
- With both variants tuned within their safe public APIs, duckdb-neo was slower than C++ in 168 of 764 jobs
  at 2,048 rows and above. After the changes to duckdb-neo in this branch it is slower in 57 and faster in
  140; the geometric mean of Rust time over C++ time went from 1.02 to 0.96.
- Over the 716 jobs measured both before and after the duckdb-neo changes, Rust's median time fell by 9%
  (geometric mean) while the C++ control moved by 2%.
- The largest remaining gap that belongs to duckdb-neo is the fixed cost per callback
  (`row_hash` over a running window: 1.30x, from 2.2x). The other large ratios left are Rust standard
  library effects (float formatting, the default hasher).
- Every duckdb-neo change was reviewed by an independent agent for soundness before or right after merging;
  each review led to fixes, two of them to real soundness holes and one to a forward-compatibility break
  with DuckDB `main`. The reviewers could read but not run code.

## What was measured, and how

| Family | Functions | Exercises |
| --- | --- | --- |
| `scalar_num` | `vs_add_one`, `vs_clamp`, `vs_is_even`, `vs_coalesce_zero`, `vs_checked_div`, `vs_mix`, `vs_strict_sqrt`, `vs_scale` | numeric scalars: projection, `WHERE` before and inside, nesting, constants, NULL rates, bind data |
| `scalar_str` | `vs_len`, `vs_upper_ascii`, `vs_wrap`, `vs_repeat`, `vs_first_word`, `vs_count_char`, `vs_has_prefix_any`, `vs_null_if_empty` | string reads and writes, inline and heap strings |
| `scalar_nested` | list, struct, array and map functions (`vs_list_sum`, `vs_list_scale`, `vs_range_list`, `vs_split`, `vs_make_point`, `vs_list_of_points`, ...) | nested readers and writers |
| `aggregate_num` | `vs_sum`, `vs_avg`, `vs_count_if`, `vs_spread`, `vs_wavg`, `vs_sum_scaled` | grouping, `FILTER`, running and sliding windows, threads |
| `aggregate_heap` | `vs_longest`, `vs_distinct_count`, `vs_median`, `vs_sorted_list`, `vs_top3`, `vs_concat_sorted` | states that own heap memory, LIST results |
| `table` | `vs_series`, `vs_grid`, `vs_words`, `vs_repeat_row`, `vs_series_step`, `vs_series_filter`, `vs_series_par` | projection and filter pushdown, `LIMIT`, parallel scans |
| `cast` | casts between `DOUBLE`, `VARCHAR`, `BIGINT` and two custom types | explicit, implicit and `TRY_CAST` |
| `copy` | `vs_lines` (text) and `vs_fixed` (binary), both directions | `COPY TO` and `COPY FROM` |
| `existing` | C++ ports of `merge_struct`, `dash_split`, `row_hash`, `int_sum`, `base56` from `benches/support` | the already tuned Rust benchmarks get a C++ peer |

Method (details in `README.md` next to this file):

- Both runners take the same arguments, run the same setup, check and timed SQL, and use the same warm-up,
  calibration and sampling. A job runs as `rust, cpp, cpp, rust` on one pinned CPU under a lock.
- Function code may only use the safe public API of its wrapper: no `unsafe`, `ffi` or `raw` in Rust, only
  `duckdb_cpp.hpp` in C++. The exception is `existing`, whose Rust side is the shared `benches/support`
  code, which uses `set_size_uninit`.
- A ratio is Rust median time divided by C++ median time; above 1 means duckdb-neo is slower. A job counts
  as slower or faster when the ratio leaves 1 ± 0.10 and the two languages' medians do not overlap.
- The stage tables below come from full runs in quick mode (10 samples, one repetition per job) on an
  AMD EPYC 9R45 with 32 cores. Quick mode is noisy for single jobs; counts and geometric means over
  hundreds of jobs are what to read. Numbers called "confirmed" were rerun with 3 or 5 repetitions.
- At one row both languages cost about 120 µs per query, which is DuckDB itself. The summaries therefore
  use jobs at 2,048 rows and above. The 283 one-row jobs have a geometric mean of 1.02 before and 1.01
  after the duckdb-neo changes (worst 1.29 and 1.13).

Three stages were measured:

1. **Round 1**: first careful pass of every function in both languages.
2. **Round 2**: both variants tuned with `perf`, within the safe APIs. This is the baseline for duckdb-neo.
3. **Final**: round 2 code, with duckdb-neo changed and the Rust variants using the new safe APIs where a
   performance-conscious user would. The C++ variants are unchanged from round 2.

## Results

Jobs at 2,048 rows and above:

| Stage | Jobs | Rust slower | Rust faster | Same | Geomean (Rust / C++) |
| --- | --- | --- | --- | --- | --- |
| Round 1 | 761 | 187 | 175 | 390 | 0.99 |
| Round 2 | 764 | 168 | 111 | 484 | 1.02 |
| Final | 764 | 57 | 140 | 563 | 0.96 |

Round 1's geometric mean is close to 1 because slow spots on both sides cancel: several C++ variants called
out-of-line row-count getters in loop conditions or validated strings per row, and several Rust variants
validated UTF-8 per read.

| Family | Jobs | Slower: r1 / r2 / final | Faster: r1 / r2 / final | Geomean: r1 / r2 / final | Worst: r1 / r2 / final |
| --- | --- | --- | --- | --- | --- |
| `aggregate_heap` | 83 | 4 / 8 / 6 | 54 / 30 / 31 | 0.79 / 0.90 / 0.89 | 2.30 / 3.92 / 3.79 |
| `aggregate_num` | 99 | 6 / 5 / 1 | 6 / 6 / 7 | 1.02 / 1.01 / 0.99 | 2.12 / 2.03 / 1.12 |
| `cast` | 86 | 6 / 6 / 0 | 38 / 13 / 20 | 0.81 / 0.96 / 0.91 | 1.18 / 1.24 / 1.06 |
| `copy` | 72 | 8 / 17 / 11 | 9 / 12 / 15 | 0.96 / 1.03 / 1.01 | 1.46 / 1.63 / 1.63 |
| `existing` | 62 | 8 / 16 / 13 | 28 / 12 / 11 | 0.94 / 1.03 / 0.99 | 2.74 / 2.23 / 1.31 |
| `scalar_nested` | 92 | 56 / 45 / 18 | 15 / 12 / 14 | 1.15 / 1.10 / 0.97 | 2.30 / 1.64 / 1.16 |
| `scalar_num` | 83 | 35 / 34 / 0 | 0 / 0 / 9 | 1.12 / 1.13 / 0.99 | 1.99 / 2.09 / 1.07 |
| `scalar_str` | 74 | 37 / 16 / 4 | 5 / 9 / 13 | 1.19 / 1.01 / 0.96 | 30.56 / 1.41 / 1.14 |
| `table` | 113 | 27 / 21 / 4 | 20 / 17 / 20 | 1.02 / 1.01 / 0.93 | 6.47 / 1.91 / 1.22 |

The round-1 `copy` ratios for `COPY TO` are not comparable with later ones: in round 2 the timed statement
was changed to write to `/dev/null`, because file system writeback dominated and varied.

Selected cases at their largest row count. Times are medians of the round 2 and final runs:

| Case | Rows | Round 1 | Round 2 | Final | Rust time | C++ time |
| --- | --- | --- | --- | --- | --- | --- |
| `scalar_num/add_one/project` | 2,000,000 | 1.25 | 1.17 | 0.98 | 6.65 → 5.54 ms | 5.68 → 5.62 ms |
| `scalar_num/add_one/nested_8` | 2,000,000 | 1.99 | 2.04 | 1.07 | 28.7 → 14.7 ms | 14.1 → 13.8 ms |
| `scalar_num/mix/nulls_0` | 2,000,000 | – | 1.30 | 0.92 | 11.7 → 7.77 ms | 8.95 → 8.41 ms |
| `scalar_num/clamp/const_bounds` | 2,000,000 | 1.30 | 1.18 | 0.96 | 10.1 → 7.83 ms | 8.61 → 8.15 ms |
| `cast/cents_to_double/project` | 2,000,000 | 0.71 | 1.20 | 1.06 | 8.56 → 6.02 ms | 7.13 → 5.69 ms |
| `scalar_str/len/long` | 100,000 | 30.56 | 1.16 | 1.06 | 740 → 615 µs | 637 → 578 µs |
| `scalar_str/upper_ascii/medium` | 1,000,000 | 1.08 | 1.40 | 1.12 | 36.5 → 29.7 ms | 26.1 → 26.6 ms |
| `table/words/long_40` | 2,000,000 | 1.44 | 1.20 | 1.07 | 66.3 → 58.7 ms | 55.3 → 55.1 ms |
| `table/series/count` | 20,000,000 | 1.61 | 1.53 | 1.04 | 5.35 → 4.16 ms | 3.50 → 4.01 ms |
| `table/repeat_row/count` | 20,000,000 | 1.81 | 1.91 | 1.10 | 3.60 → 2.08 ms | 1.89 → 1.89 ms |
| `table/grid/count` | 2,000,000 | 1.41 | 1.55 | 1.15 | 581 → 497 µs | 374 → 431 µs |
| `scalar_nested/range_list/project` | 1,000,000 | 1.43 | 1.40 | 1.06 | 16.1 → 10.2 ms | 11.5 → 9.57 ms |
| `scalar_nested/nested/scale_range_sum` | 1,000,000 | 1.88 | 1.64 | 0.98 | 26.3 → 13.5 ms | 16.0 → 13.8 ms |
| `scalar_nested/list_of_points/project` | 1,000,000 | 2.30 | 1.60 | 1.16 | 21.5 → 15.3 ms | 13.5 → 13.2 ms |
| `scalar_nested/make_point/project` | 1,000,000 | 1.44 | 1.29 | 1.02 | 9.75 → 6.82 ms | 7.57 → 6.65 ms |
| `scalar_nested/many_calls` | 1,000,000 | 1.55 | 1.41 | 1.12 | 85.9 → 68.2 ms | 61.0 → 60.8 ms |
| `copy/fixed_from/bigint` | 2,000,000 | 1.12 | 1.15 | 1.09 | 8.40 → 6.92 ms | 7.31 → 6.36 ms |
| `existing/row_hash/running` | 1,000,000 | 2.74 | 2.23 | 1.30 | 386 → 227 ms | 173 → 175 ms |
| `existing/merge_struct/nulls_100` | 1,000,000 | 1.30 | 1.33 | 1.10 | 29.6 → 23.2 ms | 22.2 → 21.0 ms |
| `existing/merge_struct/project` | 1,000,000 | 0.84 | 1.14 | 1.16 | 96.5 → 86.5 ms | 84.5 → 74.8 ms |
| `aggregate_num/window/running` | 2,000,000 | 2.12 | 2.03 | 1.05 | 286 → 220 ms | 141 → 210 ms |
| `existing/int_sum/running` | 1,000,000 | 1.33 | 2.07 | 0.98 | 138 → 110 ms | 66.7 → 112 ms |

Read the last two rows by their Rust times. On streaming windows (a running aggregate without `ORDER BY`,
where DuckDB calls update and finalize once per row) the C++ runner's time is not stable on this machine:
for the same source and query it measured about 6.7 ms, 9 ms and 11 ms per 100,000 rows in different
sessions, steady within each session. A C++ runner rebuilt from the round 2 sources behaves the same as the
current one, so it is not the binary; the cause was not found. The Rust runner stays within a few percent
across sessions. The ratios of the single-argument streaming cases therefore depend on the session:

| Case, 100,000 rows | Rust, round 2 | Rust, final | C++ (range seen) | Ratio now |
| --- | --- | --- | --- | --- |
| `existing/int_sum/running` | 14.1 ms | 11.0 to 11.5 ms | 6.7 to 11.3 ms | 0.99 to 1.23 in the last two sessions; 1.6 against the fastest C++ time seen |
| `aggregate_num/window/running` | 14.4 ms | 10.7 to 11.0 ms | 6.6 to 10.3 ms | 1.04 to 1.28; 1.6 against the fastest C++ time seen |
| `existing/row_hash/running` | 39.1 ms | 22.5 to 22.7 ms | 17.0 to 17.9 ms | 1.30 to 1.33 |
| `aggregate_heap/top3/running` | 7.3 ms | 6.7 to 6.8 ms | 6.7 to 6.9 ms | 1.00 |

What is solid is the Rust time: 22% less for the single-argument running aggregates and 42% less for
`row_hash`. The round 2 ratios of about 2.0 for `int_sum/running` and `window/running` were taken while the
C++ runner was in its fastest regime, so part of the apparent improvement to parity is the C++ control
moving, not duckdb-neo.

Confirmed with 5 repetitions at 100,000 rows on a quiet machine after all changes:
`table/repeat_row/count` 1.02, `table/grid/count` 1.07, `scalar_nested/list_of_points/project` 1.13,
`scalar_nested/many_calls` 1.12, `existing/merge_struct/project` 1.16, `existing/dash_split/count` 1.11.

## Changes to duckdb-neo

Seven lanes, each developed in its own worktree, measured against the C++ control, reviewed, fixed and
merged. All new public API is safe to call.

### A. Bulk maps for plain values and typed row executors

- `VectorReader::<T: PlainNative>::valid_values() -> Option<&[T]>`: a slice only for flat storage without a
  validity mask.
- `VectorWriter::<T: PlainNative>::{map_from, map_option_from, try_map_from}`: resolve the input's storage
  once, write validity a word at a time, and compile to a vectorized loop on the all-valid flat path.
- `MicroScalar::{unary, binary, ternary, quaternary}` with the sealed traits `RowArgument` and `RowResult`:
  row functions with NULL propagation, `Option` arguments and results, `Result` results, an all-valid fast
  path per flat/constant combination, and output sized without zero-filling (a guard zeroes it on error or
  panic). This is the peer of the C++ API's `ScalarExecutor`. Executors with an `Option` argument set
  `HasSpecialNullHandling` themselves.
- Impact: every NULL-free numeric scalar and numeric cast is now at parity (`scalar_num` 34 → 0 jobs slower,
  `cast` 6 → 0). `add_one` runs the same 4-rows-per-iteration SSE2 loop as the C++ executor.
- Not kept: making the documented `for` loop with `set_option` cheaper did not measure; its cost is the
  writer reloading its fields after every store, which the bulk API avoids.

### B and F. Fixed cost per callback

- Wrapping a vector makes fewer C API calls: the type id is read once and stored, simple types validate by
  id (`NativeElement::VALIDATES_BY_ID`), children are fetched only for nested types, chunk vector handles
  and argument counts are fetched on first use, arrays of vectors are built in place without a `Vec`.
- `Vector` is 96 bytes instead of 112 and is built where it ends up; access, storage kind and type id are
  one word. Input vectors are wrapped together with their read view.
- `Vector::make_constant` borrows its value (`impl Borrow<Value>`) and updates the vector in place.
- Impact: C API calls per row for `row_hash` over a running window went from 45 to 37 (C++: 22), and its
  time from 386 to 227 ms per million rows. `repeat_row/count` went from 1.9x to 1.1x.
- Forward compatibility: the first version of lane F wrote through the read view's data pointer. That is
  the same pointer on v2.0.1, but DuckDB `main` allocates vector buffers lazily on mutable access, so the
  view's pointer can be null there. All write paths now take their pointers from
  `duckdb_v2_vector_get_data_mutable` and the mutable validity call (`Vector::writable_data`); this gave
  back 2 to 5% of the lane's gain.
- Not kept: a per-function cache of validated argument types (bind-time types are not the vector types,
  since DuckDB inserts casts after bind), mutable states in `finalize` (0 to 5%, a breaking change), a
  cheaper `TRY_CAST` NULL pre-fill (under 3%).

### C. Strings and bytes

- Strings over 12 bytes are written into their slot field by field. The old code built the slot on the
  stack and reloaded it, which stalled the CPU on every heap string: `write_bytes` went from 15% to 1% of
  the `table/words/long_40` profile.
- `VectorWriter::set_with(row, capacity, |buffer| ..)` for `String` and `BlobValue`, with `StrBuffer`
  (accepts only `&str` and `char`, implements `fmt::Write`) and `BytesBuffer` (implements `io::Write`): the
  value is built in place, valid UTF-8 by construction, without validation or zero-filling.
- `VarcharBytes`: reads VARCHAR rows as `&[u8]`, with nothing to trust.
- `VectorWriter::{copy_row, copy_bytes_from}`: copy a byte-backed row without decoding; long values are
  always copied into the destination's arena.
- Impact: `scalar_str` 16 → 4 jobs slower; `upper_ascii/medium` 1.40 → 1.12, `words/where_like`
  1.18 → 0.97.

### D and G. Sizing without zero-fill, lists and structs

- `Vector::append(additional, |appender| ..)` with `VectorAppender`: grows a vector and writes rows in
  order without initializing them first (`push`, `push_null`, `extend_with` for plain types, `push_with`
  for strings). The vector ends with exactly the rows pushed, also on error or panic.
- `Vector<List<T>>::list_appender` with `ListAppender`: writes LIST rows while the child grows
  uninitialized, starting after existing elements (`set_elements`, `set_slice`, `set_with`,
  `map_elements`, `reserve`), plus `child_len()`.
- `struct_list_appender::<F>` (`StructListAppender`) for lists of structs with plain fields, and
  `struct_fields_writer::<F>` (`StructFieldsWriter`, sealed `PlainFields` tuples) to write struct rows from
  tuples with validity stored a word at a time.
- `Elements::iter` and `Entries::values` go through `RowIter`; map values no longer decode keys.
- Impact: `scalar_nested` 45 → 18 jobs slower, `table` 21 → 4. `series/count` 1.53 → 1.04,
  `scale_range_sum` 1.64 → 0.98, `range_list` 1.40 → 1.06, `make_point` 1.29 → 1.02.

### E. Derived structs and unions

- Validation of a derived STRUCT or UNION read every field name through a `Value` on every call
  (allocation and string comparison). A per-thread memo of already validated built-in types removes that.
  It never stores ENUM, VARIANT, GEOMETRY, unknown or aliased types, holds 16 entries, and child types are
  still validated on every call.
- The derived row writers and `UnionWriter::set_null` are inlined, with their failure paths out of line.
- Impact: `merge_struct/nulls_100` 1.33 → 1.10; with lane G, `make_point` and `norm_of_make_point` reach
  1.02 and 1.12.
- Not kept: a pointer-sized `Error` so `Result<()>` returns in a register. It measured mixed (some cases
  2 to 10% better, others as much worse) and touches about 120 call sites.

## Breaking and behaviour changes

- `HasDuckDBBytes` is now an `unsafe trait` (its implementors promise `duckdb_v2_bytes` slots). Outside
  implementors must write `unsafe impl`.
- `WritableNativeElement`'s safety contract now requires that a successful `write` initialized the whole
  slot; `PlainNative`'s states that all-zero bytes are a valid value.
- `Elements::iter()` and `Entries::values()` return the named type `RowIter` instead of an opaque iterator.
  `Entries::values()` no longer panics on a NULL key.
- `Vector::make_constant` takes `impl Borrow<Value>`; callers passing `x.into()` need a type annotation. It
  no longer calls `constant_set_valid` for non-NULL values.
- `col_count()` on `VectorCollection` and `DataChunk` fetches the count lazily and panics if DuckDB cannot
  report it (only possible for a null handle).
- Hidden derive support (`__derive`, `UnionWriters`) changed signature; the macro crate is pinned to the
  same version.
- The `rust_decimal` writer returns an error for a value that does not fit instead of writing nothing.

## What remains

Attributable to duckdb-neo:

- **Per-callback cost**, about 37 C API calls per row against 22 for `row_hash` over a running window
  (1.30x), and 25 against 16 for `int_sum` (1.0x to 1.6x depending on the C++ regime, see above). Three of the six calls per argument fetch, read and destroy an owned copy of the logical type
  only to validate it. A C API getter for a vector's type id would remove them.
- **`merge_struct`** (1.10 to 1.19x): MAP and UNION row writers; an append-style MAP writer was not built.
- **Nested readers** (`dot3`, `point_norm`, `list_sum`: 1.12 to 1.16x): ARRAY and struct readers re-test
  the storage layout per row or element.
- **`list_of_points`** (1.13x) and **`many_calls`** (1.12x): per-call wrapping of nested vectors.
- **`upper_ascii/medium`** (1.12x): the writer's length and validity pointer are reloaded per row.

Not about duckdb-neo:

- `copy/lines_to/double` and `wide` (1.3 to 1.6x): Rust's `{:e}` float formatting against libstdc++'s
  `to_chars`.
- `aggregate_heap/distinct_count/low_card` (3.8x): Rust's default SipHash against C++'s identity hash.
- `aggregate_heap/concat_sorted/sliding_9` (1.15x): `std::string` stores short strings inline.
- `existing/dash_split/count` (1.11x): `str::find(char)` in `benches/support/dash_split.rs`; a `memchr`
  prototype brought it to parity and also sped up the other `dash_split` cases. That file is shared with
  the `functions` benchmark and was left alone.

Where duckdb-neo is faster than the C++ API, and why:

- Short strings (12 bytes or fewer) are written straight into the slot (`table/grid/all_columns` 0.61).
  The C++ API's public route builds a `blob_t`, which zeroes a temporary, calls `memcpy` and reloads it.
- The C++ wrapper sets error code and text after every callback, also on success, which costs it on cases
  with many small callbacks (state init for hundreds of thousands of groups).
- Rust's sort and select are faster than libstdc++'s (`sorted_list`, `median`).

## Open questions for the owner

1. **`UncheckedString`** is a safe type whose contract says invalid UTF-8 is undefined behaviour. The v2.0
   sources show that DuckDB's VARCHAR invariant can be broken by other extensions (the C API leaves
   validation to the caller), by the Arrow scan, and by crafted database files. The lane that looked at
   this recommends keeping `String` validating, pointing byte-oriented code to `VarcharBytes`, and giving
   `UncheckedString` an `unsafe` entry point or deprecating it. Not changed here.
2. **Mutable states in aggregate `finalize`** would remove a copy for sort- or select-based aggregates. It
   measured 0 to 5% and is a breaking change. Not changed here.
3. **`benches/support/dash_split.rs`**: the `memchr` change above.
4. **The struct-name memo** keeps DuckDB type handles in a thread-local. Its destructor was checked on
   Linux for the linked and the loadable-extension build; Windows and macOS thread-exit order, and hosts
   that unload libduckdb while threads are alive, were not.

## Found along the way, outside this crate

- **DuckDB engine bug**: two subqueries calling the same v2 C API table function with filter pushdown and
  different filters are merged by the common-subplan optimizer, which compares the calls by their
  parameters only. `SELECT (SELECT count(*) FROM f(100) WHERE i = 99) + (SELECT count(*) FROM f(100) WHERE
  i >= 50)` returns 2 instead of 51 with `vs_series_filter`, in both languages. Not yet reported.
- **C++ API** (`tools/cpp`): `GetRowCount`, `GetStateCount` and `GetColumnCount` are out-of-line calls into
  the C API, and the API's own tests use them as loop conditions (up to half the profile); `AssignString`
  looks up the type and heap and validates UTF-8 per call; the `blob_t` constructor stalls on short
  strings; `WithExceptionGuard` writes error info after successful callbacks; neither API reads `SEQUENCE`
  vectors without an explicit flatten; neither exposes whether `BETWEEN` bounds are inclusive.
- **v2 C API**: a getter for a vector's type id (without copying the logical type) would make type
  validation per callback nearly free for both wrappers.

## How the work was checked

- `cargo test -p duckdb-neo`: 685 passed, 0 failed; with `--features chrono,uuid,rust_decimal,r2d2`: 702
  passed. `cargo test -p duckdb-loadable-macros --all-features`: 22 passed.
- `cargo fmt --check` clean; `cargo clippy -p duckdb-neo --all-targets -- -D warnings` clean with default
  features, with the optional features, and with `build-extension`.
- `python3 scripts/neo_versus.py check --all-rows`: all 1,091 jobs agree between Rust and C++ and with
  their expected values. The existing `functions` benchmark still runs in test mode.
- Reviews: one independent review per lane. They had no shell, so they read code and the engine sources
  but did not run tests; every accepted finding was fixed by the lane's author and covered by a test where
  one could be written. What the reviews caught: `Option` arguments of row executors behaving differently
  for constant NULLs; `copy_row` relying on a safe marker trait for memory layout; the type memo being able
  to hold catalog-backed types; the appenders relying on an unstated `write` contract; a struct writer
  marking rows valid before writing them; and the read-view write path that breaks on DuckDB `main`.

## Reproducing

```sh
python3 scripts/neo_versus.py build
python3 scripts/neo_versus.py check --all-rows
python3 scripts/neo_versus.py run --quick --max-seconds 1 --json out.json     # all jobs, about 40 minutes
python3 scripts/neo_versus.py run --filter existing/row_hash/running --rows 100000 --repetitions 5
python3 scripts/neo_versus.py perf scalar_num/add_one/project --rows 100000 --lang both
```

The raw results of the three stages are in `target/neo-versus/results/` of this worktree
(`round1-baseline.json`, `round2-eight.json` with `round2-copy.json`, `final.json`); they are not committed.
The per-family `findings/*.md` files were written after round 2 and describe the gaps as they were before
the duckdb-neo changes.
