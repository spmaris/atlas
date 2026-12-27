//! Tool definitions and tool calls of a conversation.

use thiserror::Error;

use crate::{
    chat::ChatTemplateError,
    ordered_json::{OrderedJson, get, set},
};

const NAMESPACE_SEPARATOR: &str = "::";

#[derive(Debug, Error)]
pub enum ToolDefinitionError {
    #[error("tool definition is not valid JSON")]
    Json(#[source] serde_json::Error),
    #[error("tool definition has no usable {field}")]
    Field { field: &'static str },
    #[error(transparent)]
    Name(#[from] ChatTemplateError),
}

/// A function the model may call, as the JSON text that goes into the prompt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolDefinition {
    schema: String,
    /// The whole tool as given, which ChatML prompts hold.
    declaration: String,
}

impl ToolDefinition {
    /// Reads a tool in the OpenAI form `{"type": "function", "function": {..}}`,
    /// with an optional `namespace` (a name, or an object with `name` and
    /// `description`) beside or inside `function`.
    pub fn from_json(text: &str) -> Result<Self, ToolDefinitionError> {
        let missing = |field| Err(ToolDefinitionError::Field { field });
        let tool = match OrderedJson::parse(text) {
            Ok(OrderedJson::Object(entries)) => entries,
            Ok(_) => return missing("object"),
            Err(error) => return Err(ToolDefinitionError::Json(error)),
        };
        let mut function = match get(&tool, "function") {
            Some(OrderedJson::Object(entries)) => entries.clone(),
            _ => return missing("function"),
        };
        // As `Qwen4ChatEncoder`: a tool that does not say it is a function
        // is written as one.
        let declared = get(&tool, "type").and_then(OrderedJson::as_text) == Some("function");
        let declaration = match declared {
            true => OrderedJson::Object(tool.clone()),
            false => OrderedJson::Object(vec![
                ("type".to_owned(), OrderedJson::Text("function".to_owned())),
                ("function".to_owned(), OrderedJson::Object(function.clone())),
            ]),
        }
        .to_string();
        let given = |entries| match get(entries, "namespace") {
            None | Some(OrderedJson::Null) => None,
            Some(value) => Some(value.clone()),
        };
        let namespace = given(&tool).or_else(|| given(&function));
        function.retain(|(key, _)| key != "namespace");
        let (space, about) = match &namespace {
            None => (None, None),
            Some(OrderedJson::Text(name)) => (Some(name.as_str()), None),
            Some(OrderedJson::Object(entries)) => {
                match get(entries, "name").and_then(OrderedJson::as_text) {
                    Some(name) => (
                        Some(name),
                        get(entries, "description").and_then(OrderedJson::as_text),
                    ),
                    None => return missing("namespace"),
                }
            }
            Some(_) => return missing("namespace"),
        };
        let name = match get(&function, "name").and_then(OrderedJson::as_text) {
            Some(name) => match qualified_name(name, space) {
                Ok(name) => name,
                Err(error) => return Err(ToolDefinitionError::Name(error)),
            },
            None => return missing("name"),
        };
        set(&mut function, "name", OrderedJson::Text(name));
        if let Some(about) = about.filter(|about| !about.is_empty()) {
            let own = match get(&function, "description") {
                None | Some(OrderedJson::Null) => "",
                Some(OrderedJson::Text(text)) => text,
                Some(_) => return missing("description"),
            };
            let joined = OrderedJson::Text(format!("{about}\n{own}"));
            set(&mut function, "description", joined);
        }
        Ok(Self {
            schema: OrderedJson::Object(function).to_string(),
            declaration,
        })
    }

    pub(crate) fn schema(&self) -> &str {
        &self.schema
    }

    pub(crate) fn declaration(&self) -> &str {
        &self.declaration
    }
}

/// A call an assistant turn made.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolCall {
    pub id: Option<String>,
    pub namespace: Option<String>,
    pub name: String,
    /// The arguments as the text of a JSON object.
    pub arguments: String,
}

/// One argument of a call: its value as prompt text, and whether it is a string.
pub(crate) struct Argument {
    pub(crate) name: String,
    pub(crate) value: String,
    pub(crate) is_text: bool,
}

impl ToolCall {
    pub(crate) fn qualified_name(&self) -> Result<String, ChatTemplateError> {
        // An empty namespace counts as none here, as upstream.
        let namespace = self.namespace.as_deref().filter(|space| !space.is_empty());
        qualified_name(&self.name, namespace)
    }

    /// The arguments in order. As upstream, the text may be a JSON string that
    /// holds the object, and anything else becomes one argument `arguments`.
    pub(crate) fn arguments(&self) -> Vec<Argument> {
        let parsed = match OrderedJson::parse(&self.arguments) {
            Ok(OrderedJson::Text(inner)) => OrderedJson::parse(&inner),
            other => other,
        };
        let entries = match parsed {
            Ok(OrderedJson::Object(entries)) => entries,
            Ok(_) | Err(_) => vec![(
                "arguments".to_owned(),
                OrderedJson::Text(self.arguments.clone()),
            )],
        };
        let argument = |(name, value)| match value {
            OrderedJson::Text(value) => Argument {
                name,
                value,
                is_text: true,
            },
            other => Argument {
                name,
                value: other.to_string(),
                is_text: false,
            },
        };
        entries.into_iter().map(argument).collect()
    }
}

/// `namespace::name`. The name may already carry its namespace, which then has
/// to agree with the given one.
fn qualified_name(name: &str, namespace: Option<&str>) -> Result<String, ChatTemplateError> {
    let refused = || ChatTemplateError::ToolNamespace {
        name: name.to_owned(),
    };
    let (space, bare) = match name.split_once(NAMESPACE_SEPARATOR) {
        Some((prefix, _)) if namespace.is_some_and(|given| given != prefix) => {
            return Err(refused());
        }
        Some((prefix, bare)) => (Some(prefix), bare),
        None => (namespace, name),
    };
    if bare.contains(NAMESPACE_SEPARATOR)
        || space.is_some_and(|space| space.contains(NAMESPACE_SEPARATOR))
    {
        return Err(refused());
    }
    Ok(match space {
        Some(space) => format!("{space}{NAMESPACE_SEPARATOR}{bare}"),
        None => bare.to_owned(),
    })
}
