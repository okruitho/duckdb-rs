use std::collections::HashMap;

use crate::Error;
use crate::builder_helpers::register_callback;
use crate::logical_type::LogicalType;
use crate::raw::{FromRaw, RawExt};
use crate::{
    Result,
    builder_helpers::OpaqueHandle,
    connection::Context,
    error::check_api_call,
    ffi,
    handles::{SecretFunctionBuilderHandle, SecretFunctionBuilderLink},
    secret::Secret,
};

fn create_callback<T: SecretFunctionCallbacks>(
    context: &Context,
    input: ffi::duckdb_v2_secret_handle,
    output: ffi::duckdb_v2_secret_handle,
    user_data: *mut std::ffi::c_void,
) -> Result<()> {
    let user_data: &T = unsafe {
        user_data
            .cast::<T>()
            .as_ref()
            .ok_or(Error::internal("user_data is NULL"))?
    };

    // SAFETY: both handles are borrowed for the duration of the callback; `from_raw` does not own them.
    let input = unsafe { Secret::from_raw(input) };
    let mut output = unsafe { Secret::from_raw(output) };

    T::create(user_data, context, &input, &mut output)
}

#[derive(Debug)]
pub struct SecretFunctionBuilder<T: SecretFunctionCallbacks> {
    user_data: OpaqueHandle<T>,
    named_parameters: HashMap<String, LogicalType>,
    is_default: bool,
    secret_type: String,
    provider: String,
}

impl<T: SecretFunctionCallbacks> SecretFunctionBuilder<T> {
    pub fn new(implementation: T, secret_type: impl Into<String>, provider: impl Into<String>) -> Self {
        SecretFunctionBuilder {
            user_data: OpaqueHandle::new(implementation),
            is_default: false,
            provider: provider.into(),
            secret_type: secret_type.into(),
            named_parameters: HashMap::new(),
        }
    }

    pub fn default_provider(mut self) -> Self {
        self.is_default = true;
        self
    }

    pub fn parameter(mut self, name: impl Into<String>, logical_type: LogicalType) -> Self {
        self.named_parameters.insert(name.into(), logical_type);
        self
    }

    pub fn parameters(mut self, names: impl IntoIterator<Item = (impl Into<String>, LogicalType)>) -> Self {
        self.named_parameters.extend(
            names
                .into_iter()
                .map(|(name, logical_type)| (name.into(), logical_type)),
        );
        self
    }

    fn build(&self, handle: &SecretFunctionBuilderHandle) -> Result<()> {
        check_api_call!(
            ffi::duckdb_v2_secret_function_set_user_data,
            handle.raw(),
            &mut self.user_data.to_handle()
        )?;

        if self.is_default {
            check_api_call!(
                ffi::duckdb_v2_secret_function_set_default,
                handle.raw(),
                self.is_default
            )?;
        }

        check_api_call!(
            ffi::duckdb_v2_secret_function_set_type,
            handle.raw(),
            self.secret_type.as_ptr().cast(),
            self.secret_type.len() as u64
        )?;

        check_api_call!(
            ffi::duckdb_v2_secret_function_set_provider,
            handle.raw(),
            self.provider.as_ptr().cast(),
            self.provider.len() as u64
        )?;

        register_callback!(
            T = SecretFunctionCallbacks,
            cb = ffi::duckdb_v2_secret_function_set_create_callback,
            handle = handle.raw(),
            args = (input: ffi::duckdb_v2_secret_handle, output: ffi::duckdb_v2_secret_handle, user_data: *mut std::ffi::c_void),
            exec = create_callback
        )?;

        for (name, logical_type) in &self.named_parameters {
            check_api_call!(
                ffi::duckdb_v2_secret_function_add_named_parameter,
                handle.raw(),
                name.as_ptr().cast(),
                name.len() as u64,
                logical_type.raw()
            )?;
        }

        Ok(())
    }

    #[allow(private_bounds)]
    pub fn register<C: SecretFunctionBuilderLink>(self, link: &C) -> Result<()> {
        let handle = link.create_secret_function_handle()?;

        self.build(&handle)?;

        link.register_secret_function_handle(handle)
    }
}

pub trait SecretFunctionCallbacks: Send + Sync + 'static {
    fn create(&self, context: &Context, input: &Secret<'_>, output: &mut Secret<'_>) -> Result<()>;
}
