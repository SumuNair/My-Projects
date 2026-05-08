import re
import sqlglot
from sqlglot import exp
from sqlalchemy import create_engine, text

# ===============================
# 1. BASE RESULT CLASS
# ===============================
class ValidationResult:
    def __init__(self, passed, layer, check, message):
        self.passed = passed
        self.layer = layer
        self.check = check
        self.message = message


# ===============================
# 2. PROMPT GUARD (NEW)
# ===============================
class PromptGuard:
    def build_prompt(self, question: str, schema: dict) -> str:
        return f"""
You are a strict SQL generator.

RULES:
- Use ONLY tables and columns from schema
- DO NOT hallucinate tables/columns
- ONLY SELECT queries allowed
- If unsure, return: INSUFFICIENT_SCHEMA

Schema:
{schema}

Question:
{question}

Return ONLY SQL.
"""


# ===============================
# 3. OUTPUT PARSER (NEW)
# ===============================
class OutputParser:
    def parse(self, response: str) -> str:
        if "INSUFFICIENT_SCHEMA" in response:
            raise ValueError("LLM unable to answer safely")

        if "SELECT" not in response.upper():
            raise ValueError("Invalid SQL generated")

        return response.strip()


# ===============================
# 4. SQL CLEANER
# ===============================
class SQLCleaner:
    def clean(self, sql: str) -> str:
        sql = sql.strip()
        sql = re.sub(r"--.*?$", "", sql, flags=re.MULTILINE)
        sql = re.sub(r"/\*.*?\*/", "", sql, flags=re.DOTALL)
        sql = " ".join(sql.split())
        return sql.rstrip(";").strip()


# ===============================
# 5. STATIC VALIDATOR
# ===============================
class StaticValidator:
    def validate(self, sql: str):
        try:
            ast = sqlglot.parse_one(sql)
        except Exception as e:
            return [ValidationResult(False, "static", "syntax", str(e))]

        if not isinstance(ast, exp.Select):
            return [ValidationResult(False, "static", "read_only", "Only SELECT allowed")]

        return [ValidationResult(True, "static", "ok", "OK")]


# ===============================
# 6. SCHEMA VALIDATOR
# ===============================
class SchemaValidator:
    def __init__(self, schema):
        self.schema = {k.lower(): set(v) for k, v in schema.items()}

    def validate(self, sql: str):
        ast = sqlglot.parse_one(sql)

        for table in ast.find_all(exp.Table):
            if table.name.lower() not in self.schema:
                return [ValidationResult(False, "schema", "table", f"Unknown table {table.name}")]

        return [ValidationResult(True, "schema", "ok", "OK")]


# ===============================
# 7. LOGICAL VALIDATOR
# ===============================
class LogicalValidator:
    def validate(self, question, sql):
        if "top 5" in question.lower() and "limit 5" not in sql.lower():
            return [ValidationResult(False, "logic", "limit", "Missing LIMIT 5")]

        return [ValidationResult(True, "logic", "ok", "OK")]


# ===============================
# 8. RBAC VALIDATOR
# ===============================
class RBACValidator:
    def __init__(self, permissions):
        self.permissions = permissions

    def validate(self, sql: str, role: str):
        if role not in self.permissions:
            return [ValidationResult(False, "rbac", "role", "Invalid role")]

        return [ValidationResult(True, "rbac", "ok", "OK")]


# ===============================
# 9. SELF CHECK (NEW)
# ===============================
class SelfCheck:
    def __init__(self, llm):
        self.llm = llm

    def validate(self, question, sql):
        prompt = f"""
Does this SQL correctly answer the question?

Q: {question}
SQL: {sql}

Answer YES or NO only.
"""
        result = self.llm(prompt)
        return "YES" in result.upper()


# ===============================
# 10. VALIDATION PIPELINE
# ===============================
class ValidationPipeline:
    def __init__(self, schema, permissions):
        self.cleaner = SQLCleaner()
        self.static = StaticValidator()
        self.schema = SchemaValidator(schema)
        self.logic = LogicalValidator()
        self.rbac = RBACValidator(permissions)

    def validate(self, question, sql, role):
        sql = self.cleaner.clean(sql)

        checks = []
        for validator in [self.static, self.schema, self.logic]:
            res = validator.validate(sql) if validator != self.logic else validator.validate(question, sql)
            checks.extend(res)
            if not all(r.passed for r in res):
                return False, sql, checks

        rbac_res = self.rbac.validate(sql, role)
        checks.extend(rbac_res)

        return all(r.passed for r in checks), sql, checks


# ===============================
# 11. SAFE EXECUTOR
# ===============================
class SafeExecutor:
    def __init__(self, db_url):
        self.engine = create_engine(db_url)

    def execute(self, sql):
        try:
            with self.engine.connect() as conn:
                result = conn.execute(text(sql))
                return result.fetchall()
        except Exception as e:
            return str(e)


# ===============================
# 12. MAIN GUARDED PIPELINE
# ===============================
class GuardedSQLSystem:
    def __init__(self, llm, schema, permissions, db_url):
        self.llm = llm
        self.schema = schema
        self.prompt_guard = PromptGuard()
        self.parser = OutputParser()
        self.validator = ValidationPipeline(schema, permissions)
        self.self_check = SelfCheck(llm)
        self.executor = SafeExecutor(db_url)

    def run(self, question, role):
        # Step 1: Prompt guard
        prompt = self.prompt_guard.build_prompt(question, self.schema)

        # Step 2: LLM generate
        raw_sql = self.llm(prompt)

        # Step 3: Parse
        sql = self.parser.parse(raw_sql)

        # Step 4: Validate
        passed, clean_sql, checks = self.validator.validate(question, sql, role)

        if not passed:
            return {"error": [c.message for c in checks if not c.passed]}

        # Step 5: Self-check
        if not self.self_check.validate(question, clean_sql):
            return {"error": "Self-check failed (possible hallucination)"}

        # Step 6: Execute
        result = self.executor.execute(clean_sql)

        return {
            "sql": clean_sql,
            "result": result
        }