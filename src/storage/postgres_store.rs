//! PostgreSQL source of truth. All shelf relations and extension objects are qualified.
//! Versions use a non-cycling sequence, so delete/recreate cannot revive stale jobs.
//!
//! TLS uses native-tls defaults: platform trust roots and certificate/hostname
//! verification are enabled. The driver accepts sslmode=disable/prefer/require;
//! prefer is its default and permits plaintext when the server declines TLS.
//! Use require to mandate TLS. libpq modes verify-ca/verify-full and sslrootcert
//! connection options are unsupported and fail configuration parsing; they are
//! not silently ignored. Custom roots/client identities are not configured here.
use crate::{
    embedding::EmbeddingConfig,
    error::{HypatiaError, Result},
    model::{Content, Knowledge, SearchOpts, Statement, StatementKey},
    storage::{
        settings::{PostgresSettings, VectorSettings},
        transfer::{
            EmbeddingMetadata, KnowledgeRecord, Snapshot, StatementRecord, validate_vector,
        },
    },
};
use chrono::NaiveDateTime;
use pgvector::Vector;
use postgres::{
    Client, GenericClient, Row,
    types::{ToSql, Type},
};
use serde_json::Value;
use std::{cell::RefCell, time::Duration};

use super::FtsResult;
pub struct PgStore {
    client: RefCell<Client>,
    schema: String,
    extension: String,
    // Describe the vectors on disk: the configured identity, or the stored one while adopted
    // or mismatched.
    dimensions: usize,
    model: String,
    hnsw: bool,
    identity_trusted: bool,
    stored_mismatch: Option<Box<EmbeddingMetadata>>,
    /// Tags the shelf keeps out of the vector index; see `EmbeddingConfig::skip_tags`.
    skip_tags: Vec<String>,
}
/// How an opener's configured identity relates to the stored one.
enum Binding {
    Current,
    /// An untrusted (placeholder) opener takes the stored identity as is.
    Adopted(EmbeddingMetadata),
    /// Vectors exist under a different identity: the shelf opens degraded.
    Mismatch(EmbeddingMetadata),
}
// Do not echo connection strings, SQL text, or server DETAIL (which can carry data).
fn pg_error(e: postgres::Error) -> HypatiaError {
    let code = e.code().map(|c| c.code()).unwrap_or("connection/protocol");
    let reason = match code {
        "23505" => "duplicate key",
        "23502" | "23503" | "23514" => "data constraint violation",
        "42501" => "insufficient database privileges",
        "57014" => "statement cancelled or timeout exceeded",
        "40P01" => "transaction deadlock; retry the operation",
        "40001" => "serialization conflict; retry the operation",
        "42P01" | "42703" | "42883" => "required database object or function is missing",
        "28P01" | "28000" => "authentication failed",
        "connection/protocol" => "connection or parameter encoding failure",
        _ => "database operation failed",
    };
    let message = format!("PostgreSQL: {reason} ({code})");
    if code.starts_with("23") {
        HypatiaError::Validation(message)
    } else {
        HypatiaError::Config(message)
    }
}
fn invalid(s: impl Into<String>) -> HypatiaError {
    HypatiaError::Validation(s.into())
}
fn ident(s: &str) -> String {
    format!("\"{}\"", s.replace('"', "\"\""))
}
fn catalog_info(catalog: &str) -> Result<(&'static str, &'static str)> {
    match catalog {
        "knowledge" => Ok(("knowledge", "name")),
        "statement" => Ok(("statement", "triple")),
        _ => Err(invalid("catalog must be knowledge or statement")),
    }
}
fn validate_timestamp(value: NaiveDateTime) -> Result<()> {
    use chrono::Timelike;
    if value.nanosecond() % 1000 != 0 || value.nanosecond() >= 1_000_000_000 {
        return Err(invalid(
            "PostgreSQL timestamps require microsecond precision and do not preserve leap-second encodings",
        ));
    }
    Ok(())
}

fn content_values(c: &Content) -> Result<(Value, Option<Value>, Value)> {
    Ok((
        serde_json::to_value(c)?,
        serde_json::from_str(&c.data).ok(),
        crate::engine::postgres::membership_tokens(&c.to_json_string()),
    ))
}
fn knowledge_row(r: &Row) -> Result<Knowledge> {
    Ok(Knowledge {
        name: r.try_get("name").map_err(pg_error)?,
        content: serde_json::from_value(r.try_get::<_, Value>("content").map_err(pg_error)?)?,
        created_at: r.try_get("created_at").map_err(pg_error)?,
    })
}
fn statement_row(r: &Row) -> Result<Statement> {
    Ok(Statement {
        key: StatementKey {
            head: r.try_get("head").map_err(pg_error)?,
            relation: r.try_get("relation").map_err(pg_error)?,
            tail: r.try_get("tail").map_err(pg_error)?,
        },
        content: serde_json::from_value(r.try_get::<_, Value>("content").map_err(pg_error)?)?,
        created_at: r.try_get("created_at").map_err(pg_error)?,
        tr_start: r.try_get("tr_start").map_err(pg_error)?,
        tr_end: r.try_get("tr_end").map_err(pg_error)?,
    })
}
impl PgStore {
    pub fn open(
        config: &PostgresSettings,
        vector: &VectorSettings,
        embedding: &EmbeddingConfig,
    ) -> Result<Self> {
        super::settings::validate_schema(&config.schema)?;
        // An untrusted identity is recorded as a placeholder: it rebinds as soon as a real
        // model appears, since ShelfBackend refuses to write vectors under it.
        if vector.metric != "cosine" || !matches!(vector.index.as_str(), "hnsw" | "none") {
            return Err(HypatiaError::Config(
                "PostgreSQL vectors require metric=cosine and index=hnsw or none".into(),
            ));
        }
        let dimensions = embedding.dimensions();
        if dimensions == 0 || dimensions > 16000 || (vector.index == "hnsw" && dimensions > 2000) {
            return Err(HypatiaError::Config(
                "pgvector dimensions must be 1–16000 (HNSW maximum: 2000)".into(),
            ));
        }
        if config.connect_timeout_seconds == 0
            || config.statement_timeout_ms == 0
            || config.statement_timeout_ms > i32::MAX as u64
        {
            return Err(HypatiaError::Config(
                "PostgreSQL timeouts must be positive; statement timeout must fit i32 milliseconds"
                    .into(),
            ));
        }
        let url = config.connection_url()?;
        let mut connection: postgres::Config = url.parse().map_err(|_| {
            HypatiaError::Config("Invalid PostgreSQL connection configuration".into())
        })?;
        connection.connect_timeout(Duration::from_secs(config.connect_timeout_seconds));
        let tls = native_tls::TlsConnector::builder()
            .build()
            .map_err(|_| HypatiaError::Config("Cannot initialize PostgreSQL TLS".into()))?;
        let mut client = connection
            .connect(postgres_native_tls::MakeTlsConnector::new(tls))
            .map_err(pg_error)?;
        client
            .query_one(
                "SELECT pg_catalog.set_config('statement_timeout',$1,false)",
                &[&config.statement_timeout_ms.to_string()],
            )
            .map_err(pg_error)?;
        client
            .batch_execute("SET search_path = pg_catalog")
            .map_err(pg_error)?;
        let extension:String=client.query_opt("SELECT n.nspname FROM pg_catalog.pg_extension e JOIN pg_catalog.pg_namespace n ON n.oid=e.extnamespace WHERE e.extname='vector'",&[]).map_err(pg_error)?.ok_or_else(||HypatiaError::Config("The vector extension must be preinstalled by a database administrator".into()))?.get(0);
        let mut store = Self {
            client: RefCell::new(client),
            schema: config.schema.clone(),
            extension: ident(&extension),
            dimensions,
            model: embedding.model_identity().to_string(),
            hnsw: vector.index == "hnsw",
            identity_trusted: embedding.model_identity_trusted,
            stored_mismatch: None,
            skip_tags: embedding.skip_tags.clone(),
        };
        match store.init_schema()? {
            Binding::Current => {}
            Binding::Adopted(stored) => {
                store.model = stored.model;
                store.dimensions = stored.dimensions;
            }
            Binding::Mismatch(stored) => {
                store.model = stored.model.clone();
                store.dimensions = stored.dimensions;
                store.stored_mismatch = Some(Box::new(stored));
            }
        }
        Ok(store)
    }
    pub fn schema(&self) -> &str {
        &self.schema
    }
    /// Whether the shelf gives this content a vector, as the `embeddable` column records it.
    fn embeddable_value(&self, content: &Content) -> bool {
        content.embeds_under(&self.skip_tags)
    }
    /// Identity of the vectors on disk when it differs from the configured one. The store
    /// still opens; callers must refuse vector reads and writes until `reset_embeddings`.
    pub fn stored_identity_mismatch(&self) -> Option<&EmbeddingMetadata> {
        self.stored_mismatch.as_deref()
    }
    fn table(&self, t: &str) -> String {
        format!("{}.{}", ident(&self.schema), ident(t))
    }
    /// Creates or validates the shelf schema and decides how the configured identity binds.
    fn init_schema(&self) -> Result<Binding> {
        let index = if self.hnsw { "hnsw" } else { "none" };
        let mut client = self.client.borrow_mut();
        let mut tx = client.transaction().map_err(pg_error)?;
        tx.query_one(
            "SELECT pg_catalog.pg_advisory_xact_lock(pg_catalog.hashtextextended($1,0))",
            &[&format!("hypatia:{}", self.schema)],
        )
        .map_err(pg_error)?;
        tx.batch_execute(&format!("CREATE SCHEMA IF NOT EXISTS {}; CREATE TABLE IF NOT EXISTS {}(k text PRIMARY KEY,v text NOT NULL)",ident(&self.schema),self.table("meta"))).map_err(pg_error)?;
        let expected = [
            ("schema_version", "1".to_string()),
            ("embedding_model", self.model.clone()),
            ("embedding_dimensions", self.dimensions.to_string()),
            ("vector_metric", "cosine".to_string()),
            ("vector_index", index.to_string()),
        ];
        let metadata = tx
            .query(&format!("SELECT k,v FROM {}", self.table("meta")), &[])
            .map_err(pg_error)?;
        if !metadata.is_empty() {
            let stored = |key: &str| {
                metadata
                    .iter()
                    .find(|r| r.get::<_, String>(0) == key)
                    .map(|r| r.get::<_, String>(1))
            };
            // Structure is not identity: these still require an explicit migration.
            for (key, value) in &expected {
                if matches!(*key, "embedding_model" | "embedding_dimensions") {
                    continue;
                }
                if stored(key).as_deref() != Some(value.as_str()) {
                    return Err(HypatiaError::Config(format!(
                        "PostgreSQL shelf metadata mismatch: {key}; explicit migration is required"
                    )));
                }
            }
            for table in ["knowledge", "statement", "docs", "content_versions"] {
                let exists: bool = tx
                    .query_one(
                        "SELECT pg_catalog.to_regclass($1) IS NOT NULL",
                        &[&self.table(table)],
                    )
                    .map_err(pg_error)?
                    .get(0);
                if !exists {
                    return Err(HypatiaError::Config(format!(
                        "PostgreSQL shelf object missing: {table}"
                    )));
                }
            }
            let stored_identity = match (
                stored("embedding_model"),
                stored("embedding_dimensions").and_then(|d| d.parse::<usize>().ok()),
            ) {
                (Some(model), Some(dimensions)) => EmbeddingMetadata {
                    model,
                    dimensions,
                    metric: "cosine".into(),
                },
                _ => {
                    return Err(HypatiaError::Config(
                        "PostgreSQL shelf metadata mismatch: embedding identity is missing".into(),
                    ));
                }
            };
            let configured = EmbeddingMetadata {
                model: self.model.clone(),
                dimensions: self.dimensions,
                metric: "cosine".into(),
            };
            let binding = if stored_identity == configured {
                Binding::Current
            } else if !self.identity_trusted {
                // A placeholder never replaces what is stored, so machines without the
                // model cannot flip a shared shelf's identity back and forth.
                Binding::Adopted(stored_identity)
            } else if self.any_vectors(&mut tx)? {
                // Checked without a lock: a degraded shelf opens without blocking writers.
                Binding::Mismatch(stored_identity)
            } else {
                // Block vector writers between the check and the rebind; recheck under the lock.
                tx.batch_execute(&format!(
                    "LOCK TABLE {},{} IN SHARE ROW EXCLUSIVE MODE",
                    self.table("knowledge"),
                    self.table("statement")
                ))
                .map_err(pg_error)?;
                if self.any_vectors(&mut tx)? {
                    Binding::Mismatch(stored_identity)
                } else {
                    // Nothing to invalidate: the identity is free to change.
                    let from = self.column_dimensions(&mut tx)?;
                    self.bind_identity(&mut tx, from, &configured)?;
                    Binding::Current
                }
            };
            let dimensions = match &binding {
                Binding::Current => configured.dimensions,
                Binding::Adopted(stored) | Binding::Mismatch(stored) => stored.dimensions,
            };
            // Added in place, as the pending indexes it belongs to are: a shelf created
            // before `embeddable` says every row is embeddable, which is what a shelf that
            // configures no `skip_tags` means. `backfill` settles the rest.
            for table in ["knowledge", "statement"] {
                tx.batch_execute(&format!(
                    "ALTER TABLE {t} ADD COLUMN IF NOT EXISTS embeddable boolean NOT NULL DEFAULT true;
                     DROP INDEX IF EXISTS {missing};
                     DROP INDEX IF EXISTS {version};
                     CREATE INDEX IF NOT EXISTS {key_idx} ON {t}({pk}) WHERE embedding IS NULL AND embeddable;
                     CREATE INDEX IF NOT EXISTS {clock_idx} ON {t}(content_version) WHERE embedding IS NULL AND embeddable;",
                    t = self.table(table),
                    pk = ident(catalog_info(table)?.1),
                    missing = self.table(&format!("{table}_missing_embedding_idx")),
                    version = self.table(&format!("{table}_pending_version_idx")),
                    key_idx = ident(&format!("{table}_pending_key_idx")),
                    clock_idx = ident(&format!("{table}_pending_clock_idx")),
                ))
                .map_err(pg_error)?;
            }
            self.validate_schema_structure(&mut tx, index, dimensions)?;
            tx.commit().map_err(pg_error)?;
            return Ok(binding);
        }
        tx.batch_execute(&format!(r#"
CREATE SEQUENCE {versions} AS bigint NO CYCLE;
CREATE TABLE {docs}(id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,catalog text NOT NULL CHECK(catalog IN ('knowledge','statement')),key text NOT NULL,search_vector tsvector NOT NULL,UNIQUE(catalog,key));
CREATE INDEX docs_search_idx ON {docs} USING gin(search_vector);
CREATE TABLE {knowledge}(name text PRIMARY KEY,content jsonb NOT NULL,payload jsonb,tokens jsonb NOT NULL,created_at timestamp NOT NULL DEFAULT(CURRENT_TIMESTAMP AT TIME ZONE 'UTC'),content_version bigint NOT NULL DEFAULT nextval('{versions}'::regclass),embedding {ext}.vector({dims}),embeddable boolean NOT NULL DEFAULT true);
CREATE TABLE {statement}(triple text PRIMARY KEY,head text NOT NULL,relation text NOT NULL,tail text NOT NULL,content jsonb NOT NULL,payload jsonb,tokens jsonb NOT NULL,created_at timestamp NOT NULL DEFAULT(CURRENT_TIMESTAMP AT TIME ZONE 'UTC'),tr_start timestamp,tr_end timestamp,content_version bigint NOT NULL DEFAULT nextval('{versions}'::regclass),embedding {ext}.vector({dims}),embeddable boolean NOT NULL DEFAULT true);
CREATE INDEX knowledge_payload_idx ON {knowledge} USING gin(payload jsonb_path_ops);
CREATE INDEX statement_payload_idx ON {statement} USING gin(payload jsonb_path_ops);
CREATE INDEX statement_head_idx ON {statement}(head);
CREATE INDEX statement_relation_idx ON {statement}(relation);
CREATE INDEX statement_tail_idx ON {statement}(tail);
CREATE INDEX knowledge_pending_key_idx ON {knowledge}(name) WHERE embedding IS NULL AND embeddable;
CREATE INDEX statement_pending_key_idx ON {statement}(triple) WHERE embedding IS NULL AND embeddable;
CREATE INDEX knowledge_pending_clock_idx ON {knowledge}(content_version) WHERE embedding IS NULL AND embeddable;
CREATE INDEX statement_pending_clock_idx ON {statement}(content_version) WHERE embedding IS NULL AND embeddable;
"#,versions=self.table("content_versions"),docs=self.table("docs"),knowledge=self.table("knowledge"),statement=self.table("statement"),ext=self.extension,dims=self.dimensions)).map_err(pg_error)?;
        tx.batch_execute(&crate::engine::postgres::schema_functions(&self.schema))
            .map_err(pg_error)?;
        if index == "hnsw" {
            for table in ["knowledge", "statement"] {
                self.create_hnsw_index(&mut tx, table)?;
            }
        }
        for (key, value) in expected {
            tx.execute(
                &format!("INSERT INTO {}(k,v) VALUES($1,$2)", self.table("meta")),
                &[&key, &value],
            )
            .map_err(pg_error)?;
        }
        tx.commit().map_err(pg_error)?;
        Ok(Binding::Current)
    }
    fn create_hnsw_index(&self, tx: &mut impl GenericClient, table: &str) -> Result<()> {
        tx.batch_execute(&format!(
            "CREATE INDEX {} ON {} USING hnsw(embedding {}.vector_cosine_ops)",
            ident(&format!("{table}_embedding_hnsw_idx")),
            self.table(table),
            self.extension
        ))
        .map_err(pg_error)
    }
    fn any_vectors(&self, tx: &mut impl GenericClient) -> Result<bool> {
        Ok(tx
            .query_one(
                &format!(
                    "SELECT EXISTS(SELECT 1 FROM {} WHERE embedding IS NOT NULL) OR EXISTS(SELECT 1 FROM {} WHERE embedding IS NOT NULL)",
                    self.table("knowledge"),
                    self.table("statement")
                ),
                &[],
            )
            .map_err(pg_error)?
            .get(0))
    }
    /// The embedding column's actual dimensions, which another process may have changed.
    fn column_dimensions(&self, tx: &mut impl GenericClient) -> Result<usize> {
        let typmod: i32 = tx
            .query_one(
                "SELECT a.atttypmod FROM pg_catalog.pg_attribute a WHERE a.attrelid=pg_catalog.to_regclass($1) AND a.attname='embedding' AND NOT a.attisdropped",
                &[&self.table("knowledge")],
            )
            .map_err(pg_error)?
            .get(0);
        Ok(typmod.max(0) as usize)
    }
    /// Rebinds the stored identity to `to`. Only valid while no vector exists: a dimension
    /// change retypes the all-NULL columns and rebuilds their HNSW indexes.
    fn bind_identity(
        &self,
        tx: &mut impl GenericClient,
        from_dimensions: usize,
        to: &EmbeddingMetadata,
    ) -> Result<()> {
        if from_dimensions != to.dimensions {
            for table in ["knowledge", "statement"] {
                tx.batch_execute(&format!(
                    "DROP INDEX IF EXISTS {}",
                    self.table(&format!("{table}_embedding_hnsw_idx"))
                ))
                .map_err(pg_error)?;
                tx.batch_execute(&format!(
                    "ALTER TABLE {} ALTER COLUMN embedding TYPE {ext}.vector({dims}) USING NULL::{ext}.vector({dims})",
                    self.table(table),
                    ext = self.extension,
                    dims = to.dimensions
                ))
                .map_err(pg_error)?;
                if self.hnsw {
                    self.create_hnsw_index(tx, table)?;
                }
            }
        }
        for (key, value) in [
            ("embedding_model", to.model.clone()),
            ("embedding_dimensions", to.dimensions.to_string()),
        ] {
            tx.execute(
                &format!(
                    "INSERT INTO {}(k,v) VALUES($1,$2) ON CONFLICT(k) DO UPDATE SET v=excluded.v",
                    self.table("meta")
                ),
                &[&key, &value],
            )
            .map_err(pg_error)?;
        }
        Ok(())
    }
    fn validate_schema_structure(
        &self,
        tx: &mut impl GenericClient,
        index: &str,
        dimensions: usize,
    ) -> Result<()> {
        for table in ["knowledge", "statement"] {
            let rows = tx.query("SELECT a.attname,t.typname,n.nspname,a.atttypmod,a.attnotnull FROM pg_catalog.pg_attribute a JOIN pg_catalog.pg_type t ON t.oid=a.atttypid JOIN pg_catalog.pg_namespace n ON n.oid=t.typnamespace WHERE a.attrelid=pg_catalog.to_regclass($1) AND a.attnum>0 AND NOT a.attisdropped", &[&self.table(table)]).map_err(pg_error)?;
            for (column, typ, not_null) in [
                ("content", "jsonb", true),
                ("payload", "jsonb", false),
                ("tokens", "jsonb", true),
                ("content_version", "int8", true),
                ("embeddable", "bool", true),
                ("embedding", "vector", false),
            ] {
                let valid = rows.iter().any(|r| {
                    r.get::<_, String>(0) == column
                        && r.get::<_, String>(1) == typ
                        && r.get::<_, bool>(4) == not_null
                        && if column == "embedding" {
                            ident(&r.get::<_, String>(2)) == self.extension
                                && r.get::<_, i32>(3) == dimensions as i32
                        } else {
                            r.get::<_, String>(2) == "pg_catalog"
                        }
                });
                if !valid {
                    return Err(HypatiaError::Config(format!(
                        "PostgreSQL schema mismatch: {table}.{column}"
                    )));
                }
            }
            if index == "hnsw" {
                let valid: bool = tx.query_one("SELECT EXISTS(SELECT 1 FROM pg_catalog.pg_index i JOIN pg_catalog.pg_class c ON c.oid=i.indexrelid JOIN pg_catalog.pg_am a ON a.oid=c.relam JOIN pg_catalog.pg_opclass o ON o.oid=i.indclass[0] WHERE i.indexrelid=pg_catalog.to_regclass($1) AND i.indrelid=pg_catalog.to_regclass($2) AND i.indisvalid AND a.amname='hnsw' AND o.opcname='vector_cosine_ops')", &[&self.table(&format!("{table}_embedding_hnsw_idx")), &self.table(table)]).map_err(pg_error)?.get(0);
                if !valid {
                    return Err(HypatiaError::Config(format!(
                        "PostgreSQL HNSW index is missing or invalid: {table}"
                    )));
                }
            }
        }
        for signature in [
            "jse_numeric(text)",
            "jse_json_contains(jsonb,jsonb)",
            "jse_compact(jsonb)",
        ] {
            let qualified = format!("{}.{}", ident(&self.schema), signature);
            let exists: bool = tx
                .query_one(
                    "SELECT pg_catalog.to_regprocedure($1) IS NOT NULL",
                    &[&qualified],
                )
                .map_err(pg_error)?
                .get(0);
            if !exists {
                return Err(HypatiaError::Config(format!(
                    "PostgreSQL helper function missing: {signature}"
                )));
            }
        }
        Ok(())
    }
    fn upsert_doc(
        &self,
        tx: &mut impl GenericClient,
        catalog: &str,
        key: &str,
        content: &Content,
    ) -> Result<()> {
        let f = content.fts_fields(key);
        tx.execute(&format!("INSERT INTO {}(catalog,key,search_vector) VALUES($1,$2,setweight(to_tsvector('pg_catalog.simple'::regconfig,$3),'A') || setweight(to_tsvector('pg_catalog.simple'::regconfig,$4),'D') || setweight(to_tsvector('pg_catalog.simple'::regconfig,$5),'B') || setweight(to_tsvector('pg_catalog.simple'::regconfig,$6),'C')) ON CONFLICT(catalog,key) DO UPDATE SET search_vector=excluded.search_vector",self.table("docs")),&[&catalog,&key,&f.key,&f.data,&f.tags,&f.synonyms]).map_err(pg_error)?;
        Ok(())
    }
    pub fn insert_knowledge(&self, name: &str, content: &Content) -> Result<i64> {
        let (raw, payload, tokens) = content_values(content)?;
        let mut client = self.client.borrow_mut();
        let mut tx = client.transaction().map_err(pg_error)?;
        let token=tx.query_one(&format!("INSERT INTO {}(name,content,payload,tokens,embeddable) VALUES($1,$2,$3,$4,$5) RETURNING content_version",self.table("knowledge")),&[&name,&raw,&payload,&tokens,&self.embeddable_value(content)]).map_err(pg_error)?.get(0);
        self.upsert_doc(&mut tx, "knowledge", name, content)?;
        tx.commit().map_err(pg_error)?;
        Ok(token)
    }
    pub fn update_knowledge(&self, name: &str, content: &Content) -> Result<i64> {
        let (raw, payload, tokens) = content_values(content)?;
        let mut client = self.client.borrow_mut();
        let mut tx = client.transaction().map_err(pg_error)?;
        let token=tx.query_opt(&format!("UPDATE {} SET content=$2,payload=$3,tokens=$4,embedding=NULL,embeddable=$5,content_version=nextval('{}'::regclass) WHERE name=$1 RETURNING content_version",self.table("knowledge"),self.table("content_versions")),&[&name,&raw,&payload,&tokens,&self.embeddable_value(content)]).map_err(pg_error)?.ok_or_else(||HypatiaError::NotFound{kind:"knowledge".into(),key:name.into()})?.get(0);
        self.upsert_doc(&mut tx, "knowledge", name, content)?;
        tx.commit().map_err(pg_error)?;
        Ok(token)
    }
    pub fn get_knowledge(&self, name: &str) -> Result<Option<Knowledge>> {
        self.client
            .borrow_mut()
            .query_opt(
                &format!(
                    "SELECT name,content,created_at FROM {} WHERE name=$1",
                    self.table("knowledge")
                ),
                &[&name],
            )
            .map_err(pg_error)?
            .as_ref()
            .map(knowledge_row)
            .transpose()
    }
    /// Idempotent: returns `None` when the triple already exists; nothing is written.
    pub fn insert_statement(
        &self,
        key: &StatementKey,
        content: &Content,
        tr_start: Option<NaiveDateTime>,
        tr_end: Option<NaiveDateTime>,
    ) -> Result<Option<i64>> {
        for value in [tr_start, tr_end].into_iter().flatten() {
            validate_timestamp(value)?;
        }
        let (raw, payload, tokens) = content_values(content)?;
        let triple = key.to_csv_key();
        let mut client = self.client.borrow_mut();
        let mut tx = client.transaction().map_err(pg_error)?;
        let Some(row)=tx.query_opt(&format!("INSERT INTO {}(triple,head,relation,tail,content,payload,tr_start,tr_end,tokens,embeddable) VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9,$10) ON CONFLICT(triple) DO NOTHING RETURNING content_version",self.table("statement")),&[&triple,&key.head,&key.relation,&key.tail,&raw,&payload,&tr_start,&tr_end,&tokens,&self.embeddable_value(content)]).map_err(pg_error)? else {
            return Ok(None);
        };
        let token: i64 = row.get(0);
        self.upsert_doc(&mut tx, "statement", &triple, content)?;
        tx.commit().map_err(pg_error)?;
        Ok(Some(token))
    }
    pub fn update_statement(
        &self,
        key: &StatementKey,
        content: &Content,
        tr_start: Option<NaiveDateTime>,
        tr_end: Option<NaiveDateTime>,
    ) -> Result<i64> {
        for value in [tr_start, tr_end].into_iter().flatten() {
            validate_timestamp(value)?;
        }
        let (raw, payload, tokens) = content_values(content)?;
        let triple = key.to_csv_key();
        let mut client = self.client.borrow_mut();
        let mut tx = client.transaction().map_err(pg_error)?;
        let token=tx.query_opt(&format!("UPDATE {} SET content=$2,payload=$3,tr_start=$4,tr_end=$5,tokens=$6,embedding=NULL,embeddable=$7,content_version=nextval('{}'::regclass) WHERE triple=$1 RETURNING content_version",self.table("statement"),self.table("content_versions")),&[&triple,&raw,&payload,&tr_start,&tr_end,&tokens,&self.embeddable_value(content)]).map_err(pg_error)?.ok_or_else(||HypatiaError::NotFound{kind:"statement".into(),key:triple.clone()})?.get(0);
        self.upsert_doc(&mut tx, "statement", &triple, content)?;
        tx.commit().map_err(pg_error)?;
        Ok(token)
    }
    pub fn get_statement(&self, key: &StatementKey) -> Result<Option<Statement>> {
        self.client
            .borrow_mut()
            .query_opt(
                &format!("SELECT * FROM {} WHERE triple=$1", self.table("statement")),
                &[&key.to_csv_key()],
            )
            .map_err(pg_error)?
            .as_ref()
            .map(statement_row)
            .transpose()
    }
    fn delete(&self, catalog: &str, key: &str) -> Result<()> {
        let (table, pk) = catalog_info(catalog)?;
        let mut client = self.client.borrow_mut();
        let mut tx = client.transaction().map_err(pg_error)?;
        if tx
            .execute(
                &format!("DELETE FROM {} WHERE {pk}=$1", self.table(table)),
                &[&key],
            )
            .map_err(pg_error)?
            == 0
        {
            return Err(HypatiaError::NotFound {
                kind: catalog.into(),
                key: key.into(),
            });
        }
        tx.execute(
            &format!(
                "DELETE FROM {} WHERE catalog=$1 AND key=$2",
                self.table("docs")
            ),
            &[&catalog, &key],
        )
        .map_err(pg_error)?;
        tx.commit().map_err(pg_error)
    }
    pub fn delete_knowledge(&self, name: &str) -> Result<()> {
        self.delete("knowledge", name)
    }
    pub fn delete_statement(&self, key: &StatementKey) -> Result<()> {
        self.delete("statement", &key.to_csv_key())
    }
    fn query(&self, sql: &str, values: Vec<Value>) -> Result<Vec<Row>> {
        let mut client = self.client.borrow_mut();
        let stmt = client.prepare(sql).map_err(pg_error)?;
        if values.len() != stmt.params().len() {
            return Err(invalid("query parameter count mismatch"));
        }
        let params: Vec<Box<dyn ToSql + Sync>> = values
            .iter()
            .zip(stmt.params())
            .map(|(v, t)| parameter(v, t))
            .collect::<Result<_>>()?;
        let refs: Vec<&(dyn ToSql + Sync)> = params.iter().map(|p| p.as_ref()).collect();
        client.query(&stmt, &refs).map_err(pg_error)
    }
    pub fn query_knowledge(&self, sql: &str, params: Vec<Value>) -> Result<Vec<Knowledge>> {
        self.query(sql, params)?.iter().map(knowledge_row).collect()
    }
    pub fn query_statements(&self, sql: &str, params: Vec<Value>) -> Result<Vec<Statement>> {
        self.query(sql, params)?.iter().map(statement_row).collect()
    }
    pub fn query_khop(
        &self,
        head: &str,
        relation: Option<&str>,
        depth: i64,
    ) -> Result<Vec<Statement>> {
        if depth <= 0 {
            return Ok(vec![]);
        }
        if depth > 100 {
            return Err(invalid("k-hop depth cannot exceed 100"));
        }
        // UNION deduplicates identical (edge,depth) states, bounding cyclic expansion.
        let sql = format!(
            "WITH RECURSIVE hop AS (SELECT triple,tail,1::bigint AS depth FROM {s} WHERE head=$1 AND ($2::text IS NULL OR relation=$2) UNION SELECT s.triple,s.tail,h.depth+1 FROM hop h JOIN {s} s ON s.head=h.tail WHERE h.depth<$3 AND ($2::text IS NULL OR s.relation=$2)), nearest AS (SELECT triple,min(depth) AS depth FROM hop GROUP BY triple) SELECT s.* FROM nearest n JOIN {s} s ON s.triple=n.triple ORDER BY n.depth,s.created_at DESC,s.triple",
            s = self.table("statement")
        );
        self.client
            .borrow_mut()
            .query(&sql, &[&head, &relation, &depth])
            .map_err(pg_error)?
            .iter()
            .map(statement_row)
            .collect()
    }
    pub fn embedding_version(&self, catalog: &str, key: &str) -> Result<Option<i64>> {
        let (table, pk) = catalog_info(catalog)?;
        Ok(self
            .client
            .borrow_mut()
            .query_opt(
                &format!(
                    "SELECT content_version FROM {} WHERE {pk}=$1",
                    self.table(table)
                ),
                &[&key],
            )
            .map_err(pg_error)?
            .map(|r| r.get(0)))
    }
    /// Single conditional UPDATE is the linearization point for background work.
    pub fn install_embedding(
        &self,
        catalog: &str,
        key: &str,
        version: i64,
        vector: &[f32],
    ) -> Result<bool> {
        let (table, pk) = catalog_info(catalog)?;
        validate_vector(vector, self.dimensions)?;
        let vector = Vector::from(vector.to_vec());
        Ok(self
            .client
            .borrow_mut()
            .execute(
                // Conditional on the stored identity: after a concurrent rebind by another
                // process this is a no-op and the row stays pending.
                &format!(
                    "UPDATE {} SET embedding=$3 WHERE {pk}=$1 AND content_version=$2 AND embeddable AND EXISTS(SELECT 1 FROM {meta} WHERE k='embedding_model' AND v=$4) AND EXISTS(SELECT 1 FROM {meta} WHERE k='embedding_dimensions' AND v=$5)",
                    self.table(table),
                    meta = self.table("meta")
                ),
                &[
                    &key,
                    &version,
                    &vector,
                    &self.model,
                    &self.dimensions.to_string(),
                ],
            )
            .map_err(pg_error)?
            == 1)
    }
    /// The rows whose `field` really is an array, and the canonical tokens of
    /// its elements. The elements come from `tokens`, which spells them exactly
    /// as the SQLite index does; `content` decides which rows qualify, because a
    /// field an entry left out is stored as JSON null and tokenized as the empty
    /// string, indistinguishable in `tokens` from a declared global scope.
    fn array_elements(&self, table: &str) -> String {
        format!(
            "SELECT v.value FROM {t} q, LATERAL jsonb_array_elements_text(q.tokens -> $1) AS v(value) \
             WHERE jsonb_typeof(q.content -> $1) = 'array'",
            t = self.table(table)
        )
    }

    /// Distinct values of an array content field across both catalogs, with the
    /// number of entries carrying each, ordered by value.
    ///
    /// A sequential scan: no PostgreSQL index can enumerate the elements of a
    /// JSONB array. GIN answers membership, not enumeration, and `jsonb_path_ops`
    /// stores hashes, so the values could not be read back from it at all. A
    /// shelf would need a posting table of its own before this gets faster, which
    /// only pays off in the millions of entries.
    pub fn field_values(&self, field: &str) -> Result<Vec<(String, i64)>> {
        let (knowledge, _) = catalog_info("knowledge")?;
        let (statement, _) = catalog_info("statement")?;
        // Every path in tokens holds a de-duplicated array, so one row
        // contributes each of its values exactly once.
        Ok(self
            .client
            .borrow_mut()
            .query(
                &format!(
                    "SELECT t.value, count(*) FROM ({} UNION ALL {}) t GROUP BY t.value ORDER BY t.value",
                    self.array_elements(knowledge),
                    self.array_elements(statement)
                ),
                &[&field],
            )
            .map_err(pg_error)?
            .iter()
            .map(|r| (r.get(0), r.get(1)))
            .collect())
    }

    /// Whether any entry lists `value` in `field`. Agrees with `field_values`
    /// on what counts as a value.
    pub fn field_value_exists(&self, field: &str, value: &str) -> Result<bool> {
        let (knowledge, _) = catalog_info("knowledge")?;
        let (statement, _) = catalog_info("statement")?;
        Ok(self
            .client
            .borrow_mut()
            .query_one(
                &format!(
                    "SELECT EXISTS(SELECT 1 FROM ({} UNION ALL {}) t WHERE t.value = $2)",
                    self.array_elements(knowledge),
                    self.array_elements(statement)
                ),
                &[&field, &value],
            )
            .map_err(pg_error)?
            .get(0))
    }

    /// Entries still waiting for a vector; served by the `*_missing_embedding_idx` indexes.
    pub fn pending_count(&self, catalog: &str) -> Result<usize> {
        let (table, _) = catalog_info(catalog)?;
        let n: i64 = self
            .client
            .borrow_mut()
            .query_one(
                &format!(
                    "SELECT count(*) FROM {} WHERE embedding IS NULL AND embeddable",
                    self.table(table)
                ),
                &[],
            )
            .map_err(pg_error)?
            .get(0);
        Ok(n as usize)
    }
    /// Whether this version of an entry still lacks a vector.
    pub fn is_pending(&self, catalog: &str, key: &str, version: i64) -> Result<bool> {
        let (table, key_column) = catalog_info(catalog)?;
        Ok(self
            .client
            .borrow_mut()
            .query_one(
                &format!(
                    "SELECT EXISTS(SELECT 1 FROM {} WHERE {}=$1 AND content_version=$2 AND embedding IS NULL AND embeddable)",
                    self.table(table),
                    ident(key_column)
                ),
                &[&key, &version],
            )
            .map_err(pg_error)?
            .get(0))
    }
    /// Pending entries across both catalogs, counted no further than `limit` in each.
    pub fn pending_up_to(&self, limit: i64) -> Result<usize> {
        let (knowledge, _) = catalog_info("knowledge")?;
        let (statement, _) = catalog_info("statement")?;
        let n: i64 = self
            .client
            .borrow_mut()
            .query_one(
                &format!(
                    "SELECT (SELECT count(*) FROM (SELECT 1 FROM {} WHERE embedding IS NULL AND embeddable LIMIT $1) k)
                          + (SELECT count(*) FROM (SELECT 1 FROM {} WHERE embedding IS NULL AND embeddable LIMIT $1) s)",
                    self.table(knowledge),
                    self.table(statement)
                ),
                &[&limit],
            )
            .map_err(pg_error)?
            .get(0);
        Ok(n as usize)
    }
    /// Up to `limit` pending entries across both catalogs, most recently written first.
    /// Returns (catalog, key, content, version).
    pub fn newest_missing_embeddings(
        &self,
        limit: i64,
    ) -> Result<Vec<(String, String, Content, i64)>> {
        self.client
            .borrow_mut()
            .query(
                &format!(
                    "SELECT 'knowledge'::text,name,content,content_version FROM {} WHERE embedding IS NULL AND embeddable UNION ALL SELECT 'statement'::text,triple,content,content_version FROM {} WHERE embedding IS NULL AND embeddable ORDER BY 4 DESC LIMIT $1",
                    self.table("knowledge"),
                    self.table("statement")
                ),
                &[&limit],
            )
            .map_err(pg_error)?
            .iter()
            .map(|r| {
                Ok((
                    r.get(0),
                    r.get(1),
                    serde_json::from_value(r.get(2))?,
                    r.get(3),
                ))
            })
            .collect()
    }
    pub fn meta_value(&self, key: &str) -> Result<Option<String>> {
        Ok(self
            .client
            .borrow_mut()
            .query_opt(
                &format!("SELECT v FROM {} WHERE k=$1", self.table("meta")),
                &[&key],
            )
            .map_err(pg_error)?
            .map(|r| r.get(0)))
    }
    pub fn set_meta_value(&self, key: &str, value: &str) -> Result<()> {
        self.client
            .borrow_mut()
            .execute(
                &format!(
                    "INSERT INTO {}(k,v) VALUES($1,$2) ON CONFLICT(k) DO UPDATE SET v=excluded.v",
                    self.table("meta")
                ),
                &[&key, &value],
            )
            .map_err(pg_error)?;
        Ok(())
    }
    /// Reads and rewrites one value under a transaction lock on its key, so a concurrent
    /// writer's update is never lost. `change` returns the new value, or `None` to keep it;
    /// it runs while the connection is borrowed and must not use the store.
    pub fn update_meta_value(
        &self,
        key: &str,
        change: impl FnOnce(Option<String>) -> Result<Option<String>>,
    ) -> Result<()> {
        let mut client = self.client.borrow_mut();
        let mut tx = client.transaction().map_err(pg_error)?;
        tx.query_one(
            "SELECT pg_catalog.pg_advisory_xact_lock(pg_catalog.hashtextextended($1,0))",
            &[&format!("hypatia:{}:{key}", self.schema)],
        )
        .map_err(pg_error)?;
        let current = tx
            .query_opt(
                &format!("SELECT v FROM {} WHERE k=$1", self.table("meta")),
                &[&key],
            )
            .map_err(pg_error)?
            .map(|r| r.get(0));
        if let Some(value) = change(current)? {
            tx.execute(
                &format!(
                    "INSERT INTO {}(k,v) VALUES($1,$2) ON CONFLICT(k) DO UPDATE SET v=excluded.v",
                    self.table("meta")
                ),
                &[&key, &value],
            )
            .map_err(pg_error)?;
        }
        tx.commit().map_err(pg_error)?;
        Ok(())
    }
    /// Explicit re-embedding reset: drops every vector and rebinds the identity to `metadata`.
    /// Every row receives a new token, including already-missing embeddings, so all
    /// outstanding workers are invalidated.
    pub fn reset_embeddings(&mut self, metadata: &EmbeddingMetadata) -> Result<()> {
        {
            let mut client = self.client.borrow_mut();
            let mut tx = client.transaction().map_err(pg_error)?;
            // Serialize with concurrent opens, which may rebind the identity themselves.
            tx.query_one(
                "SELECT pg_catalog.pg_advisory_xact_lock(pg_catalog.hashtextextended($1,0))",
                &[&format!("hypatia:{}", self.schema)],
            )
            .map_err(pg_error)?;
            for table in ["knowledge", "statement"] {
                tx.execute(
                    &format!(
                        "UPDATE {} SET embedding=NULL,content_version=nextval('{}'::regclass)",
                        self.table(table),
                        self.table("content_versions")
                    ),
                    &[],
                )
                .map_err(pg_error)?;
            }
            let from = self.column_dimensions(&mut tx)?;
            self.bind_identity(&mut tx, from, metadata)?;
            tx.commit().map_err(pg_error)?;
        }
        self.model = metadata.model.clone();
        self.dimensions = metadata.dimensions;
        self.stored_mismatch = None;
        Ok(())
    }
    fn clear_embedding(&self, catalog: &str, key: &str) -> Result<()> {
        let (table, pk) = catalog_info(catalog)?;
        self.client.borrow_mut().execute(&format!("UPDATE {} SET embedding=NULL,content_version=nextval('{}'::regclass) WHERE {pk}=$1",self.table(table),self.table("content_versions")),&[&key]).map_err(pg_error)?;
        Ok(())
    }
    pub fn clear_knowledge_embedding(&self, name: &str) -> Result<()> {
        self.clear_embedding("knowledge", name)
    }
    pub fn clear_statement_embedding(&self, triple: &str) -> Result<()> {
        self.clear_embedding("statement", triple)
    }
    pub fn missing_embeddings(
        &self,
        catalog: &str,
        after_key: Option<&str>,
        limit: i64,
    ) -> Result<Vec<(String, Content, i64)>> {
        let (table, pk) = catalog_info(catalog)?;
        if limit < 0 {
            return Err(invalid("embedding page limit must be nonnegative"));
        }
        self.client.borrow_mut().query(&format!("SELECT {pk},content,content_version FROM {} WHERE embedding IS NULL AND embeddable AND ($1::text IS NULL OR {pk}>$1) ORDER BY {pk} LIMIT $2",self.table(table)),&[&after_key,&limit]).map_err(pg_error)?.iter().map(|r|Ok((r.get(0),serde_json::from_value(r.get(1))?,r.get(2)))).collect()
    }
    /// Brings the stored `embeddable` answers back in line with the shelf's current
    /// `skip_tags`, then drops the vectors of entries it now says the shelf does not embed,
    /// and reports how many. Run when `skip_tags` changes: rows written under the old rule
    /// carry its answer, and a vector nothing would rebuild is still a semantic search hit.
    /// `install_embedding` tests the same column, so a writer that read a row before the
    /// recompute cannot put its vector back.
    pub fn clear_skipped_embeddings(&self) -> Result<usize> {
        let skipped = &self.skip_tags;
        let mut client = self.client.borrow_mut();
        let mut tx = client.transaction().map_err(pg_error)?;
        let mut cleared = 0;
        for table in ["knowledge", "statement"] {
            // COALESCE, because `jsonb_exists_any` is strict: content with no `tags` key
            // would otherwise decide to NULL, which is neither embeddable nor clearable.
            let decided = "(content->'embed' IS DISTINCT FROM 'false'::jsonb AND NOT jsonb_exists_any(COALESCE(content->'tags','[]'::jsonb),$1::text[]))";
            tx.execute(
                &format!(
                    "UPDATE {} SET embeddable={decided} WHERE embeddable IS DISTINCT FROM {decided}",
                    self.table(table)
                ),
                &[skipped],
            )
            .map_err(pg_error)?;
            cleared += tx
                .execute(
                    &format!(
                        "UPDATE {} SET embedding=NULL WHERE embedding IS NOT NULL AND NOT embeddable",
                        self.table(table)
                    ),
                    &[],
                )
                .map_err(pg_error)?;
        }
        tx.commit().map_err(pg_error)?;
        Ok(cleared as usize)
    }
    fn entries(&self, catalog: &str, present: bool) -> Result<Vec<(String, String)>> {
        let (table, pk) = catalog_info(catalog)?;
        Ok(self.client.borrow_mut().query(&format!("SELECT {pk},content::text FROM {} WHERE (embedding IS NOT NULL)=$1 ORDER BY {pk}",self.table(table)),&[&present]).map_err(pg_error)?.iter().map(|r|(r.get(0),r.get(1))).collect())
    }
    pub fn knowledge_with_embeddings(&self) -> Result<Vec<(String, String)>> {
        self.entries("knowledge", true)
    }
    pub fn knowledge_without_embeddings(&self) -> Result<Vec<(String, String)>> {
        self.entries("knowledge", false)
    }
    pub fn statements_without_embeddings(&self) -> Result<Vec<(String, String)>> {
        self.entries("statement", false)
    }
    pub fn embedding_row_count(&self, catalog: &str) -> Result<usize> {
        let (table, _) = catalog_info(catalog)?;
        let n: i64 = self
            .client
            .borrow_mut()
            .query_one(
                &format!(
                    "SELECT count(*) FROM {} WHERE embedding IS NOT NULL",
                    self.table(table)
                ),
                &[],
            )
            .map_err(pg_error)?
            .get(0);
        Ok(n as usize)
    }
    pub fn doc_id_by_key(&self, catalog: &str, key: &str) -> Result<Option<i64>> {
        catalog_info(catalog)?;
        Ok(self
            .client
            .borrow_mut()
            .query_opt(
                &format!(
                    "SELECT id FROM {} WHERE catalog=$1 AND key=$2",
                    self.table("docs")
                ),
                &[&catalog, &key],
            )
            .map_err(pg_error)?
            .map(|r| r.get(0)))
    }
    pub fn rows_by_doc_ids(
        &self,
        catalog: &str,
        ids: &[i64],
    ) -> Result<Vec<(i64, String, String)>> {
        let (table, pk) = catalog_info(catalog)?;
        Ok(self.client.borrow_mut().query(&format!("SELECT d.id,s.{pk},s.content::text FROM {} s JOIN {} d ON d.key=s.{pk} AND d.catalog=$1 WHERE d.id=ANY($2)",self.table(table),self.table("docs")),&[&catalog,&ids]).map_err(pg_error)?.iter().map(|r|(r.get(0),r.get(1),r.get(2))).collect())
    }
    fn vector_search(
        &self,
        catalog: &str,
        vector: &[f32],
        limit: i64,
    ) -> Result<Vec<(String, String, f64)>> {
        let (table, pk) = catalog_info(catalog)?;
        validate_vector(vector, self.dimensions)?;
        if limit < 0 {
            return Err(invalid("vector search limit must be nonnegative"));
        }
        let vector = Vector::from(vector.to_vec());
        // Bare distance ORDER BY plus LIMIT permits the HNSW access path.
        Ok(self.client.borrow_mut().query(&format!("SELECT {pk},content::text,embedding OPERATOR({ext}.<=>) $1 AS distance FROM {table} WHERE embedding IS NOT NULL ORDER BY embedding OPERATOR({ext}.<=>) $1 LIMIT $2",table=self.table(table),ext=self.extension),&[&vector,&limit]).map_err(pg_error)?.iter().map(|r|(r.get(0),r.get(1),r.get(2))).collect())
    }
    /// Search among the `target` entries that satisfy `filter`. An HNSW scan applies the
    /// filter to the candidates it collects: pgvector 0.8 keeps collecting until `limit`
    /// pass, older versions stop at `hnsw.ef_search`. Whatever still comes back short is
    /// ranked exactly instead.
    pub fn vector_search_where(
        &self,
        target: crate::model::QueryTarget,
        vector: &[f32],
        limit: i64,
        filter: &crate::engine::filter::SqlFilter,
    ) -> Result<Vec<(String, String, f64)>> {
        let (table, pk) = catalog_info(target.table_name())?;
        validate_vector(vector, self.dimensions)?;
        if limit < 0 {
            return Err(invalid("vector search limit must be nonnegative"));
        }
        // The filter binds $1…$n; the query vector and the limit follow it.
        let (v, l) = (filter.params.len() + 1, filter.params.len() + 2);
        let ext = &self.extension;
        let rows = format!(
            "SELECT {pk},content::text,embedding OPERATOR({ext}.<=>) ${v} AS distance FROM {} AS q WHERE embedding IS NOT NULL AND ({})",
            self.table(table),
            filter.fragment
        );
        let mut client = self.client.borrow_mut();
        // SET LOCAL lasts until the transaction ends, which dropping it does.
        let mut tx = client.transaction().map_err(pg_error)?;
        if self.hnsw {
            let version: String = tx
                .query_one(
                    "SELECT extversion FROM pg_catalog.pg_extension WHERE extname='vector'",
                    &[],
                )
                .map_err(pg_error)?
                .get(0);
            let mut settings = format!("SET LOCAL hnsw.ef_search = {}", limit.clamp(40, 1000));
            if Self::iterative_scans(&version) {
                settings.push_str("; SET LOCAL hnsw.iterative_scan = strict_order");
            }
            tx.batch_execute(&settings).map_err(pg_error)?;
        }
        let mut query = |sql: &str| -> Result<Vec<(String, String, f64)>> {
            let stmt = tx.prepare(sql).map_err(pg_error)?;
            if stmt.params().len() != l {
                return Err(invalid("query parameter count mismatch"));
            }
            let mut params: Vec<Box<dyn ToSql + Sync>> = filter
                .params
                .iter()
                .zip(stmt.params())
                .map(|(value, ty)| parameter(value, ty))
                .collect::<Result<_>>()?;
            params.push(Box::new(Vector::from(vector.to_vec())));
            params.push(Box::new(limit));
            let refs: Vec<&(dyn ToSql + Sync)> = params.iter().map(|p| p.as_ref()).collect();
            Ok(tx
                .query(&stmt, &refs)
                .map_err(pg_error)?
                .iter()
                .map(|r| (r.get(0), r.get(1), r.get(2)))
                .collect())
        };
        let hits = query(&format!(
            "{rows} ORDER BY embedding OPERATOR({ext}.<=>) ${v} LIMIT ${l}"
        ))?;
        if !self.hnsw || hits.len() as i64 >= limit {
            return Ok(hits);
        }
        // A materialized CTE has no distance order for the index to serve.
        query(&format!(
            "WITH hits AS MATERIALIZED ({rows}) SELECT * FROM hits ORDER BY distance LIMIT ${l}"
        ))
    }
    /// Whether pgvector `version` has iterative index scans, added in 0.8.0.
    fn iterative_scans(version: &str) -> bool {
        let mut parts = version.split('.').map(str::parse::<u32>);
        matches!((parts.next(), parts.next()), (Some(Ok(major)), Some(Ok(minor))) if (major, minor) >= (0, 8))
    }
    /// Prepares `filter` against `target`'s table, so a field the table lacks fails
    /// before anything is embedded.
    pub fn check_filter(
        &self,
        target: crate::model::QueryTarget,
        filter: &crate::engine::filter::SqlFilter,
    ) -> Result<()> {
        let (table, _) = catalog_info(target.table_name())?;
        let sql = format!(
            "SELECT 1 FROM {} AS q WHERE ({})",
            self.table(table),
            filter.fragment
        );
        match self.client.borrow_mut().prepare(&sql) {
            Ok(_) => Ok(()),
            Err(e) => Err(match e.as_db_error() {
                // The message names only the column the filter spelled.
                Some(db) if *db.code() == postgres::error::SqlState::UNDEFINED_COLUMN => {
                    crate::engine::filter::unknown_field(table, db.message())
                }
                _ => pg_error(e),
            }),
        }
    }
    pub fn vector_search_knowledge(
        &self,
        vector: &[f32],
        limit: i64,
    ) -> Result<Vec<(String, String, f64)>> {
        self.vector_search("knowledge", vector, limit)
    }
    pub fn vector_search_statements(
        &self,
        vector: &[f32],
        limit: i64,
    ) -> Result<Vec<(String, String, f64)>> {
        self.vector_search("statement", vector, limit)
    }
    pub fn search(&self, query: &str, opts: &SearchOpts) -> Result<Vec<FtsResult>> {
        if opts.limit < 0 || opts.offset < 0 {
            return Err(invalid("search limit and offset must be nonnegative"));
        }
        let segmented = crate::text::segment_for_fts(query);
        let mut quoted = false;
        let query = segmented
            .split_whitespace()
            .filter(|word| {
                let explicit_and = !quoted && *word == "AND";
                if word.chars().filter(|c| *c == '"').count() % 2 == 1 {
                    quoted = !quoted;
                }
                !explicit_and
            })
            .collect::<Vec<_>>()
            .join(" ");
        // PG weights are D,C,B,A and in [0,1]. Preserve 1:3:5:10 and lower-is-better.
        // Engine-level scope filter, mirroring the SQLite backend: an entry
        // matches when it carries the scope, declares the global scope `""`, or
        // carries no scopes at all (scope-less entries are global too). A global
        // entry (scope-less or carrying `""`) is eligible for every scope filter.
        //
        // The clause is a CASE rather than an OR chain on purpose: `a OR b OR c`
        // leaves the evaluation order to the planner, and `jsonb_array_length`
        // raises an error on a non-array (a scope list hand-written as a bare
        // string, say) and on SQL NULL. Guarding array-only functions inside the
        // array branch keeps the result deterministic: no branch can error, an
        // array is the only shape that can carry a scope, and every other shape
        // — absent key, JSON null, non-array — is global, which is what the old
        // short-circuit intended.
        let sql = format!(
            "SELECT d.id,d.catalog,d.key,COALESCE(k.content,s.content)::text AS content,-ts_rank(ARRAY[0.1,0.3,0.5,1.0]::real[],d.search_vector,q.query)::double precision AS rank FROM {docs} d CROSS JOIN websearch_to_tsquery('pg_catalog.simple'::regconfig,$1) AS q(query) LEFT JOIN {knowledge} k ON d.catalog='knowledge' AND k.name=d.key LEFT JOIN {statement} s ON d.catalog='statement' AND s.triple=d.key WHERE d.search_vector @@ q.query AND ($2::text IS NULL OR d.catalog=$2) AND ($5::text IS NULL OR CASE WHEN jsonb_typeof((COALESCE(k.content,s.content)->'scopes')) = 'array' THEN (jsonb_array_length((COALESCE(k.content,s.content)->'scopes')) = 0 OR (COALESCE(k.content,s.content)->'scopes') @> to_jsonb($5::text) OR (COALESCE(k.content,s.content)->'scopes') @> '[\"\"]'::jsonb) ELSE TRUE END) ORDER BY rank,d.id LIMIT $3 OFFSET $4",
            docs = self.table("docs"),
            knowledge = self.table("knowledge"),
            statement = self.table("statement")
        );
        Ok(self
            .client
            .borrow_mut()
            .query(
                &sql,
                &[
                    &query,
                    &opts.catalog,
                    &opts.limit,
                    &opts.offset,
                    &opts.scope,
                ],
            )
            .map_err(pg_error)?
            .iter()
            .map(|r| FtsResult {
                id: r.get("id"),
                catalog: r.get("catalog"),
                key: r.get("key"),
                content: r.get("content"),
                rank: r.get("rank"),
            })
            .collect())
    }
    pub fn rebuild_indexes(&self) -> Result<()> {
        let mut client = self.client.borrow_mut();
        let mut tx = client.transaction().map_err(pg_error)?;
        tx.batch_execute(&format!(
            "LOCK TABLE {},{},{} IN EXCLUSIVE MODE",
            self.table("knowledge"),
            self.table("statement"),
            self.table("docs")
        ))
        .map_err(pg_error)?;
        for (table, pk) in [("knowledge", "name"), ("statement", "triple")] {
            for row in tx
                .query(
                    &format!("SELECT {pk},content FROM {}", self.table(table)),
                    &[],
                )
                .map_err(pg_error)?
            {
                let key: String = row.get(0);
                let content: Content = serde_json::from_value(row.get(1))?;
                let (_, payload, tokens) = content_values(&content)?;
                tx.execute(
                    &format!(
                        "UPDATE {} SET payload=$2,tokens=$3 WHERE {pk}=$1",
                        self.table(table)
                    ),
                    &[&key, &payload, &tokens],
                )
                .map_err(pg_error)?;
                self.upsert_doc(&mut tx, table, &key, &content)?;
            }
            tx.batch_execute(&format!("REINDEX TABLE {}", self.table(table)))
                .map_err(pg_error)?;
        }
        tx.batch_execute(&format!("REINDEX TABLE {}", self.table("docs")))
            .map_err(pg_error)?;
        tx.commit().map_err(pg_error)
    }
    pub fn snapshot(&self) -> Result<Snapshot> {
        let mut client = self.client.borrow_mut();
        let mut tx = client
            .build_transaction()
            .isolation_level(postgres::IsolationLevel::RepeatableRead)
            .read_only(true)
            .start()
            .map_err(pg_error)?;
        let knowledge = tx
            .query(
                &format!("SELECT * FROM {} ORDER BY name", self.table("knowledge")),
                &[],
            )
            .map_err(pg_error)?
            .iter()
            .map(|r| {
                Ok(KnowledgeRecord {
                    knowledge: knowledge_row(r)?,
                    embedding: r
                        .try_get::<_, Option<Vector>>("embedding")
                        .map_err(pg_error)?
                        .map(|v| v.to_vec()),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let statements = tx
            .query(
                &format!("SELECT * FROM {} ORDER BY triple", self.table("statement")),
                &[],
            )
            .map_err(pg_error)?
            .iter()
            .map(|r| {
                Ok(StatementRecord {
                    statement: statement_row(r)?,
                    embedding: r
                        .try_get::<_, Option<Vector>>("embedding")
                        .map_err(pg_error)?
                        .map(|v| v.to_vec()),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        tx.commit().map_err(pg_error)?;
        // Without vectors there is no identity to carry: a placeholder must not block imports.
        let has_vectors = knowledge.iter().any(|r| r.embedding.is_some())
            || statements.iter().any(|r| r.embedding.is_some());
        Ok(Snapshot {
            format_version: 1,
            embedding: has_vectors.then(|| EmbeddingMetadata {
                model: self.model.clone(),
                dimensions: self.dimensions,
                metric: "cosine".into(),
            }),
            knowledge,
            statements,
        })
    }
    pub fn import_snapshot(&self, snapshot: &Snapshot) -> Result<()> {
        snapshot.validate()?;
        for record in &snapshot.knowledge {
            validate_timestamp(record.knowledge.created_at)?;
        }
        for record in &snapshot.statements {
            let s = &record.statement;
            for value in [Some(s.created_at), s.tr_start, s.tr_end]
                .into_iter()
                .flatten()
            {
                validate_timestamp(value)?;
            }
        }
        if let Some(meta) = &snapshot.embedding {
            if meta.model != self.model
                || meta.dimensions != self.dimensions
                || meta.metric != "cosine"
            {
                return Err(invalid(
                    "snapshot embedding metadata does not match target shelf",
                ));
            }
        }
        let mut client = self.client.borrow_mut();
        let mut tx = client.transaction().map_err(pg_error)?;
        tx.batch_execute(&format!(
            "LOCK TABLE {},{},{} IN EXCLUSIVE MODE",
            self.table("knowledge"),
            self.table("statement"),
            self.table("docs")
        ))
        .map_err(pg_error)?;
        let occupied:bool=tx.query_one(&format!("SELECT EXISTS(SELECT 1 FROM {}) OR EXISTS(SELECT 1 FROM {}) OR EXISTS(SELECT 1 FROM {})",self.table("knowledge"),self.table("statement"),self.table("docs")),&[]).map_err(pg_error)?.get(0);
        if occupied {
            return Err(invalid("snapshot import requires an empty target shelf"));
        }
        for record in &snapshot.knowledge {
            let k = &record.knowledge;
            let (raw, payload, tokens) = content_values(&k.content)?;
            let embedding = record.embedding.clone().map(Vector::from);
            tx.execute(&format!("INSERT INTO {}(name,content,payload,created_at,embedding,tokens,embeddable) VALUES($1,$2,$3,$4,$5,$6,$7)",self.table("knowledge")),&[&k.name,&raw,&payload,&k.created_at,&embedding,&tokens,&self.embeddable_value(&k.content)]).map_err(pg_error)?;
            self.upsert_doc(&mut tx, "knowledge", &k.name, &k.content)?;
        }
        for record in &snapshot.statements {
            let s = &record.statement;
            let triple = s.key.to_csv_key();
            let (raw, payload, tokens) = content_values(&s.content)?;
            let embedding = record.embedding.clone().map(Vector::from);
            tx.execute(&format!("INSERT INTO {}(triple,head,relation,tail,content,payload,created_at,tr_start,tr_end,embedding,tokens,embeddable) VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12)",self.table("statement")),&[&triple,&s.key.head,&s.key.relation,&s.key.tail,&raw,&payload,&s.created_at,&s.tr_start,&s.tr_end,&embedding,&tokens,&self.embeddable_value(&s.content)]).map_err(pg_error)?;
            self.upsert_doc(&mut tx, "statement", &triple, &s.content)?;
        }
        tx.commit().map_err(pg_error)
    }
}
#[cfg(test)]
mod timestamp_tests {
    use super::*;
    #[test]
    fn rejects_precision_loss_before_database_write() {
        let date = chrono::NaiveDate::from_ymd_opt(2026, 1, 1).unwrap();
        assert!(validate_timestamp(date.and_hms_nano_opt(0, 0, 0, 123456000).unwrap()).is_ok());
        assert!(validate_timestamp(date.and_hms_nano_opt(0, 0, 0, 123456001).unwrap()).is_err());
    }
}

fn parameter(value: &Value, ty: &Type) -> Result<Box<dyn ToSql + Sync>> {
    macro_rules! typed {
        ($t:ty,$v:expr) => {{
            let v: Option<$t> = if value.is_null() { None } else { Some($v) };
            return Ok(Box::new(v));
        }};
    }
    let bad = || {
        invalid(format!(
            "query parameter cannot be converted to PostgreSQL {}",
            ty.name()
        ))
    };
    match *ty {
        Type::TEXT | Type::VARCHAR | Type::BPCHAR | Type::NAME | Type::UNKNOWN => {
            typed!(String, value.as_str().ok_or_else(bad)?.to_string())
        }
        Type::BOOL => typed!(bool, value.as_bool().ok_or_else(bad)?),
        Type::INT2 => typed!(
            i16,
            i16::try_from(value.as_i64().ok_or_else(bad)?).map_err(|_| bad())?
        ),
        Type::INT4 => typed!(
            i32,
            i32::try_from(value.as_i64().ok_or_else(bad)?).map_err(|_| bad())?
        ),
        Type::INT8 => typed!(i64, value.as_i64().ok_or_else(bad)?),
        Type::FLOAT4 => {
            let n = value.as_f64().unwrap_or(0.0) as f32;
            if !value.is_null() && (!value.is_number() || !n.is_finite()) {
                return Err(bad());
            }
            typed!(f32, n)
        }
        Type::FLOAT8 => typed!(f64, value.as_f64().ok_or_else(bad)?),
        Type::JSON | Type::JSONB => Ok(Box::new(value.clone())),
        Type::TEXT_ARRAY | Type::VARCHAR_ARRAY => typed!(
            Vec<String>,
            value
                .as_array()
                .ok_or_else(bad)?
                .iter()
                .map(|v| v.as_str().map(str::to_string).ok_or_else(bad))
                .collect::<Result<Vec<_>>>()?
        ),
        Type::INT8_ARRAY => typed!(
            Vec<i64>,
            value
                .as_array()
                .ok_or_else(bad)?
                .iter()
                .map(|v| v.as_i64().ok_or_else(bad))
                .collect::<Result<Vec<_>>>()?
        ),
        Type::TIMESTAMP => typed!(
            NaiveDateTime,
            parse_timestamp(value.as_str().ok_or_else(bad)?)?
        ),
        Type::TIMESTAMPTZ => typed!(
            chrono::DateTime<chrono::Utc>,
            chrono::DateTime::parse_from_rfc3339(value.as_str().ok_or_else(bad)?)
                .map_err(|_| bad())?
                .with_timezone(&chrono::Utc)
        ),
        Type::DATE => typed!(
            chrono::NaiveDate,
            chrono::NaiveDate::parse_from_str(value.as_str().ok_or_else(bad)?, "%Y-%m-%d")
                .map_err(|_| bad())?
        ),
        _ => Err(invalid(format!(
            "unsupported PostgreSQL query parameter type: {}",
            ty.name()
        ))),
    }
}
fn parse_timestamp(text: &str) -> Result<NaiveDateTime> {
    NaiveDateTime::parse_from_str(text, "%Y-%m-%d %H:%M:%S%.f")
        .or_else(|_| NaiveDateTime::parse_from_str(text, "%Y-%m-%dT%H:%M:%S%.f"))
        .or_else(|_| chrono::DateTime::parse_from_rfc3339(text).map(|t| t.naive_utc()))
        .map_err(|_| invalid("invalid timestamp query parameter"))
}
