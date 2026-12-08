// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Schema-first typed state tree (architecture §4.4, F A27).
//!
//! Every component publishes a typed state tree whose schema is written before
//! its first instruction, so diagnostics, the test oracle and a person read the
//! same answer. The schema is a closed, ordered set of named fields with fixed
//! value types; a [`StateTree`] can only hold what its schema declares, and a
//! schema with no fields publishes nothing (it is refused with
//! `ADMISSION_NO_STATE_TREE`, matching the manifest admission rule).

use sol_abi::{ADMISSION_NO_STATE_TREE, ARGUMENT_INVALID_FIELD, SolError};

use crate::manifest::is_valid_identifier;

/// Upper bound on schema fields. A single state tree is a diagnostic surface,
/// not a database; anything larger is several trees.
pub const MAX_SCHEMA_FIELDS: usize = 256;

/// The closed set of value types a state-tree field may declare.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FieldType {
    /// Boolean flag.
    Bool,
    /// Unsigned 64-bit counter or gauge.
    U64,
    /// Signed 64-bit value.
    I64,
    /// Short UTF-8 string capped at `max_len` bytes.
    Str(u16),
    /// Opaque bytes capped at `max_len` bytes (diagnostic blobs, small dumps).
    Bytes(u16),
}

impl FieldType {
    /// Check that `value` has this type and respects its length cap.
    #[must_use]
    pub const fn matches(&self, value: &StateValue) -> bool {
        match (self, value) {
            (Self::Bool, StateValue::Bool(_))
            | (Self::U64, StateValue::U64(_))
            | (Self::I64, StateValue::I64(_)) => true,
            (Self::Str(max), StateValue::Str(s)) => s.len() <= *max as usize,
            (Self::Bytes(max), StateValue::Bytes(b)) => b.len() <= *max as usize,
            _ => false,
        }
    }

    /// The value type's default before the component writes anything.
    #[must_use]
    pub const fn default_value(&self) -> StateValue {
        match self {
            Self::Bool => StateValue::Bool(false),
            Self::U64 => StateValue::U64(0),
            Self::I64 => StateValue::I64(0),
            Self::Str(_) => StateValue::Str(String::new()),
            Self::Bytes(_) => StateValue::Bytes(Vec::new()),
        }
    }
}

/// One declared field of a [`StateSchema`], in declaration order.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct SchemaField {
    pub(crate) name: String,
    pub(crate) ty: FieldType,
}

impl SchemaField {
    /// The declared field name (a valid canonical identifier).
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The declared value type.
    #[must_use]
    pub const fn ty(&self) -> FieldType {
        self.ty
    }
}

/// The schema a component declares before its first instruction (F A27).
///
/// Field order is declaration order; the tree, its snapshot and every reader
/// walk fields in exactly this order, so `(seed, commit)` runs and their
/// diagnostics agree byte-for-byte.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct StateSchema {
    id: String,
    fields: Vec<SchemaField>,
}

impl StateSchema {
    /// Declare a schema with the given published identifier.
    ///
    /// The identifier must satisfy the same canonical rules as the manifest's
    /// `state_schema` (no control, whitespace, path separators, or traversal).
    ///
    /// # Errors
    ///
    /// `ARGUMENT_INVALID_FIELD` (`detail = 0`) when `id` is not a valid
    /// identifier.
    pub fn new(id: &str) -> Result<Self, SolError> {
        if !is_valid_identifier(id) {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(0));
        }
        Ok(Self {
            id: id.to_owned(),
            fields: Vec::new(),
        })
    }

    /// Declare one more field, in order.
    ///
    /// # Errors
    ///
    /// `ARGUMENT_INVALID_FIELD` (`detail = existing ordinal`) for a duplicate
    /// name, (`detail = the schema's declared id`) when the name is not a valid
    /// identifier, and (`detail = MAX_SCHEMA_FIELDS`) past the field ceiling.
    pub fn field(mut self, name: &str, ty: FieldType) -> Result<Self, SolError> {
        if self.fields.len() >= MAX_SCHEMA_FIELDS {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(MAX_SCHEMA_FIELDS as u32));
        }
        let Some(existing) = self.ordinal(name) else {
            if !is_valid_identifier(name) {
                return Err(ARGUMENT_INVALID_FIELD.with_detail(0));
            }
            self.fields.push(SchemaField {
                name: name.to_owned(),
                ty,
            });
            return Ok(self);
        };
        Err(ARGUMENT_INVALID_FIELD.with_detail(existing as u32))
    }

    /// The published schema identifier (matches the manifest's `state_schema`).
    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    /// The declared fields, in declaration order.
    #[must_use]
    pub fn fields(&self) -> &[SchemaField] {
        &self.fields
    }

    /// The zero-based ordinal of `name`, if declared.
    #[must_use]
    pub fn ordinal(&self, name: &str) -> Option<usize> {
        self.fields.iter().position(|f| f.name == name)
    }
}

/// One typed value in a [`StateTree`]. The set is closed; adding a variant is
/// an ABI-visible change every reader must learn.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum StateValue {
    /// Boolean flag.
    Bool(bool),
    /// Unsigned 64-bit counter or gauge.
    U64(u64),
    /// Signed 64-bit value.
    I64(i64),
    /// Short UTF-8 string.
    Str(String),
    /// Opaque bytes.
    Bytes(Vec<u8>),
}

impl StateValue {
    /// The type of this value, as a [`FieldType`] with the type's canonical
    /// unbounded cap. Only the kind matters here; caps are schema policy.
    #[must_use]
    pub const fn kind(&self) -> FieldType {
        match self {
            Self::Bool(_) => FieldType::Bool,
            Self::U64(_) => FieldType::U64,
            Self::I64(_) => FieldType::I64,
            // The kind-level cap `u16::MAX` never rejects: caps are checked
            // against the schema's declared cap, not this nominal one.
            Self::Str(_) => FieldType::Str(u16::MAX),
            Self::Bytes(_) => FieldType::Bytes(u16::MAX),
        }
    }
}

/// A typed state tree instance: every field its schema declares, with values.
///
/// Construction fills every declared field with its type's default, so the
/// published answer is always complete — a reader never sees a half-written
/// tree.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct StateTree {
    schema: StateSchema,
    values: Vec<StateValue>,
    seq: u64,
}

impl StateTree {
    /// Build a tree over `schema`, every field at its default value.
    ///
    /// # Errors
    ///
    /// `ADMISSION_NO_STATE_TREE` when the schema declares no fields: a
    /// component that publishes nothing diagnosable has no state tree, and the
    /// manifest admission rule refuses exactly that.
    pub fn build(schema: StateSchema) -> Result<Self, SolError> {
        if schema.fields.is_empty() {
            return Err(ADMISSION_NO_STATE_TREE);
        }
        let values = schema
            .fields
            .iter()
            .map(|f| f.ty.default_value())
            .collect::<Vec<_>>();
        Ok(Self {
            schema,
            values,
            seq: 0,
        })
    }

    /// The published schema identifier.
    #[must_use]
    pub fn id(&self) -> &str {
        &self.schema.id
    }

    /// The tree's published generation (assigned by the component from
    /// `Env::next_seq`); `0` marks a tree that has not been published yet.
    #[must_use]
    pub const fn seq(&self) -> u64 {
        self.seq
    }

    /// Stamp the published generation (deterministic — from `Env` only).
    pub fn set_seq(&mut self, seq: u64) {
        self.seq = seq;
    }

    /// Write a field by name, type-checked against the schema.
    ///
    /// # Errors
    ///
    /// `ARGUMENT_INVALID_FIELD` with `detail = declared field count` when the
    /// name matches no declared field (there is no offending ordinal to name),
    /// and `detail = field ordinal` for a type mismatch or a string/byte value
    /// past the field's declared cap.
    pub fn set(&mut self, name: &str, value: StateValue) -> Result<(), SolError> {
        let Some(ordinal) = self.schema.ordinal(name) else {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(self.schema.fields.len() as u32));
        };
        let ty = self.schema.fields[ordinal].ty;
        if !ty.matches(&value) {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(ordinal as u32));
        }
        self.values[ordinal] = value;
        Ok(())
    }

    /// Read a field by name.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&StateValue> {
        let ordinal = self.schema.ordinal(name)?;
        Some(&self.values[ordinal])
    }

    /// The declared schema this tree was built from.
    #[must_use]
    pub const fn schema(&self) -> &StateSchema {
        &self.schema
    }

    /// Walk `(name, value)` pairs in declaration order — the deterministic
    /// order diagnostics, the test oracle and a person all read.
    pub fn snapshot(&self) -> impl Iterator<Item = (&str, &StateValue)> {
        self.schema
            .fields
            .iter()
            .map(|f| f.name.as_str())
            .zip(self.values.iter())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_fills_every_declared_field_with_its_default() {
        let schema = StateSchema::new("soliton.test.v1")
            .expect("valid id")
            .field("ready", FieldType::Bool)
            .expect("unique")
            .field("count", FieldType::U64)
            .expect("unique")
            .field("offset", FieldType::I64)
            .expect("unique")
            .field("label", FieldType::Str(16))
            .expect("unique")
            .field("blob", FieldType::Bytes(8))
            .expect("unique");
        let tree = StateTree::build(schema).expect("non-empty schema");

        assert_eq!(tree.id(), "soliton.test.v1");
        assert_eq!(tree.seq(), 0);
        let snapshot: Vec<_> = tree.snapshot().collect();
        assert_eq!(snapshot.len(), 5);
        assert_eq!(snapshot[0], ("ready", &StateValue::Bool(false)));
        assert_eq!(snapshot[1], ("count", &StateValue::U64(0)));
        assert_eq!(snapshot[2], ("offset", &StateValue::I64(0)));
        assert_eq!(snapshot[3], ("label", &StateValue::Str(String::new())));
        assert_eq!(snapshot[4], ("blob", &StateValue::Bytes(Vec::new())));
    }

    #[test]
    fn set_type_checks_and_respects_declared_caps() {
        let schema = StateSchema::new("soliton.caps.v1")
            .expect("valid id")
            .field("label", FieldType::Str(4))
            .expect("unique")
            .field("blob", FieldType::Bytes(2))
            .expect("unique");
        let mut tree = StateTree::build(schema).expect("non-empty schema");

        // Type mismatch names the offending field ordinal.
        assert_eq!(
            tree.set("label", StateValue::U64(1)),
            Err(ARGUMENT_INVALID_FIELD.with_detail(0))
        );
        // Over-cap string names the ordinal too.
        assert_eq!(
            tree.set("label", StateValue::Str("too long".to_owned())),
            Err(ARGUMENT_INVALID_FIELD.with_detail(0))
        );
        assert_eq!(
            tree.set("blob", StateValue::Bytes(vec![0; 3])),
            Err(ARGUMENT_INVALID_FIELD.with_detail(1))
        );
        // At-cap values write cleanly.
        tree.set("label", StateValue::Str("abcd".to_owned()))
            .expect("at cap");
        tree.set("blob", StateValue::Bytes(vec![1, 2]))
            .expect("at cap");
        assert_eq!(tree.get("label"), Some(&StateValue::Str("abcd".to_owned())));
    }

    #[test]
    fn unknown_field_refusal_names_the_declared_count() {
        let schema = StateSchema::new("soliton.known.v1")
            .expect("valid id")
            .field("a", FieldType::U64)
            .expect("unique")
            .field("b", FieldType::U64)
            .expect("unique");
        let mut tree = StateTree::build(schema).expect("non-empty schema");
        assert_eq!(
            tree.set("c", StateValue::U64(1)),
            Err(ARGUMENT_INVALID_FIELD.with_detail(2)),
            "detail = declared field count when nothing matched"
        );
    }

    #[test]
    fn empty_schema_publishes_nothing_and_is_refused() {
        let schema = StateSchema::new("soliton.empty.v1").expect("valid id");
        assert_eq!(StateTree::build(schema), Err(ADMISSION_NO_STATE_TREE));
    }

    #[test]
    fn schema_rejects_bad_ids_duplicate_names_and_ceiling() {
        // Schema ids follow the manifest's canonical identifier rules.
        assert_eq!(
            StateSchema::new(""),
            Err(ARGUMENT_INVALID_FIELD.with_detail(0))
        );
        assert_eq!(
            StateSchema::new("has space"),
            Err(ARGUMENT_INVALID_FIELD.with_detail(0))
        );
        assert_eq!(
            StateSchema::new("a/b"),
            Err(ARGUMENT_INVALID_FIELD.with_detail(0))
        );

        let schema = StateSchema::new("soliton.dup.v1")
            .expect("valid id")
            .field("x", FieldType::U64)
            .expect("first");
        // `field` consumes the builder; clone for each refusal probe.
        assert_eq!(
            schema.clone().field("x", FieldType::U64),
            Err(ARGUMENT_INVALID_FIELD.with_detail(0)),
            "duplicate name names the existing ordinal"
        );
        assert_eq!(
            schema.clone().field("bad name", FieldType::U64),
            Err(ARGUMENT_INVALID_FIELD.with_detail(0))
        );

        // Ceiling: MAX_SCHEMA_FIELDS + 1 fields refused with the ceiling detail.
        let mut schema = StateSchema::new("soliton.max.v1").expect("valid id");
        for i in 0..MAX_SCHEMA_FIELDS {
            schema = schema
                .field(&format!("f{i}"), FieldType::U64)
                .expect("within ceiling");
        }
        assert_eq!(
            schema.field("overflow", FieldType::U64),
            Err(ARGUMENT_INVALID_FIELD.with_detail(MAX_SCHEMA_FIELDS as u32))
        );
    }

    #[test]
    fn seq_stamps_the_published_generation() {
        let schema = StateSchema::new("soliton.seq.v1")
            .expect("valid id")
            .field("n", FieldType::U64)
            .expect("unique");
        let mut tree = StateTree::build(schema).expect("non-empty schema");
        tree.set_seq(7);
        assert_eq!(tree.seq(), 7);
    }

    #[test]
    fn snapshot_order_is_declaration_order_not_alphabetical() {
        let schema = StateSchema::new("soliton.order.v1")
            .expect("valid id")
            .field("zulu", FieldType::U64)
            .expect("unique")
            .field("alpha", FieldType::U64)
            .expect("unique");
        let tree = StateTree::build(schema).expect("non-empty schema");
        let names: Vec<_> = tree.snapshot().map(|(n, _)| n).collect();
        assert_eq!(names, ["zulu", "alpha"]);
    }
}
