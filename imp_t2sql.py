
from sqlalchemy import create_engine,inspect,text
from dotenv import load_dotenv
import time
import re
from dataclasses import dataclass
import sqlglot
from sqlglot import exp
from anthropic import AnthropicBedrock
import os 


load_dotenv()

# print("ENV TEST")
# print("Model:", os.getenv("BEDROCK_MODEL_ID"))
# print("Region:", os.getenv("AWS_REGION"))
# print("Key exists:", bool(os.getenv("AWS_ACCESS_KEY_ID")))

class SchemaBuilder:
    def __init__(self, DB_URL):
        self.engine = create_engine(DB_URL, pool_pre_ping= True,pool_size =5, max_overflow=10)
        self.inspector = inspect(self.engine)
        self._cache: dict | None = None   # schema cache

    def _load_cache(self):
        """Build full schema dict once and store it."""
        tables = self.inspector.get_table_names()
        cache = {}
        for table in tables:
            columns = self.inspector.get_columns(table)
            fks = self.inspector.get_foreign_keys(table)
            cache[table] = {"columns": columns, "foreign_keys": fks}
        self._cache = cache

    def refresh(self):
        """Call this after migrations or schema changes."""
        self._cache = None
        self._load_cache()

    def get_schema_context(self, relevant_tables=None):
        if self._cache is None:
            self._load_cache()
        tables = relevant_tables or list(self._cache.keys())
        schema_parts = []
        for table in tables:
            data = self._cache[table]
            col_descriptions = [
            f"{c['name']} {c['type']} {'NULL' if c['nullable'] else 'NOT NULL'}"
            for c in data["columns"]]
            table_desc = f"Table: {table}\n" + "\n".join(col_descriptions)
        if data["foreign_keys"]:
            table_desc += "\n Foreign Keys:\n"
        for fk in data["foreign_keys"]:
            table_desc += f"  {fk['constrained_columns']} -> {fk['referred_table']}\n"
        schema_parts.append(table_desc)
        return "\n\n".join(schema_parts)

    def get_schema_dict(self) -> dict[str, list[str]]:
        """Return {table: [col, ...]} for validators."""
        if self._cache is None:
            self._load_cache()
        return {t: [c["name"] for c in d["columns"]] for t, d in self._cache.items()}

    
    
    def get_sample_data(self,table,limit=3):

        if not re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", table):
            raise ValueError("Invalid table name")
        valid_tables = self.inspector.get_table_names()
        if table not in valid_tables:
            raise ValueError(f"Table '{table}' does not exist in the database.")
        limit = int(limit)
        limit = min(limit,10)
        query = text(f"SELECT * FROM {table} LIMIT :limit")
        with self.engine.connect() as conn:
            result = conn.execute(query,{"limit":limit})
            return result.fetchall()


class TableSelector:
    def __init__(self,schema_builder):
        self.schema_builder = schema_builder
        self.table_descriptions = self._build_table_index()
    def _build_table_index(self):

        tables = self.schema_builder.inspector.get_table_names()
        descriptions ={}
        for table in tables:
            columns = self.schema_builder.inspector.get_columns(table)
            col_names = [col['name'] for col in columns]
            # combine table name and column names for matching
            descriptions[table] = f"{table} {' '.join(col_names)}"
        return descriptions
    def select_relevant_tables(self,question, max_tables = 5):
        
        question_lower = question.lower()
        scored_tables = []
        for table,description in self.table_descriptions.items():
            # Count keyword matches
            score = sum(
                1 for word in question_lower.split()
                if word in description.lower()
            )
            if score >0:
                scored_tables.append((table,score))
        # Sort by score and return top matches
        scored_tables.sort(key=lambda x: x[1],reverse = True)
        return [ table for table, _ in scored_tables[:max_tables]]

class PromptEngine:
    def __init__(self,schema_builder):
        self.schema_builder = schema_builder
    def build_prompt(self,question,relevant_tables):

        schema_context = self.schema_builder.get_schema_context(relevant_tables)
        prompt = f""" You are a SQL expert.Generate a SQL query based on the user's question.

Database Schema:
{schema_context}

Important Rules:
1. Only use tables and columns from the schema above.
2. Generate valid PostgreSQL syntax.
3. Use proper JOIN conditions when combining tables.
4. Add appropriate WHERE clauses for filtering.
5. Return ONLY the SQL query, no explanations.
6. Do not use DELETE, DROP, UPDATE or INSERT statements.
7. Use table aliases for readability.
8. Add LIMIT clauses for potentially large result sets.

User Question: {question}
SQL Query: """
        
        return prompt
    
    def build_prompt_with_examples(self,question,relevant_tables):
        schema_context = self.schema_builder.get_schema_context(relevant_tables)

        examples = """
Example 1:
Question : How many orders were placed in the last month?
SQL:
SELECT COUNT(*) FROM orders WHERE order_date >= CURRENT_DATE - INTERVAL '1 month';
Example 2:
Question: List all customers who have not placed an order.
SQL:
SELECT c.customer_id, c.name FROM customers c LEFT JOIN orders o ON c.customer_id = o.customer_id WHERE o.order_id IS NULL;
Example 3:  
Question: List top 10 products by revenue
SQL:
SELECT p.product_id, p.name, SUM(oi.quantity * oi.price) AS revenue
FROM products p JOIN order_items oi ON p.product_id = oi.product_id
GROUP BY p.product_id, p.name
ORDER BY revenue DESC
LIMIT 10;
"""
        prompt = f""" You are a SQL expert.Generate a SQL query based on the user's question.

Database Schema:
{schema_context}
{examples}

Rules:
-Use the exact table and column names from the schema.
-Only SELECT queries are allowed( no DELETE, DROP, UPDATE, or INSERT).
- Add LIMIT clauses to prevent large result sets.
- Use proper JOIN conditions.
-Return ONLY the SQL query.

User Question: 
{question}

SQL Query:"""
        return prompt
    

class SQLGenerator:
    def __init__(self,model_id: str):
        
        self.model_id = model_id
        self.client = AnthropicBedrock()
    
    def generate_sql(self,prompt: str,max_retries: int=3) ->str:
        for attempt in range(max_retries):
            try:
                message = self.client.messages.create(
                            model=self.model_id,
                            temperature=0.1,
                            max_tokens=500,
                            messages=[ 
                                {"role":"user",
                                 "content":("You are a SQL expert. Generate only valid SQL queries.\n\n"
                                             f"{prompt}"),
                            
                                 }],)
                
               # Anthropic returns content as blocks; collect text blocks only
                parts = []
                for block in message.content:
                    if getattr(block, "type", None) == "text":
                        parts.append(getattr(block,"text",""))

                sql = "".join(parts).strip()
                return sql

            except Exception as e:
                if attempt == max_retries - 1:
                    raise Exception(
                        f"Failed to generate SQL after {max_retries} attempts: {str(e)}"
                    )
                time.sleep(2 ** attempt)
        
class ValidationResult:
    def __init__(self,passed,layer,check,message):
        self.passed = passed
        self.layer = layer
        self.check = check
        self.message = message


class SQLCleaner:
    def clean(self, sql: str) -> str:
        sql = sql.strip()
        sql = sql.replace("```sql", "").replace("```", "").strip()
        sql = " ".join(sql.split())
        if sql.endswith(";"):
            sql = sql[:-1].strip()
        return sql

class StaticValidator:
    
    dangerous_patterns = tuple(
        node for node in [
            getattr(exp, "Delete", None),
            getattr(exp, "Update", None),
            getattr(exp, "Drop", None),
            getattr(exp, "Insert", None),
            getattr(exp, "Create", None),
            getattr(exp, "Alter", None),
            getattr(exp, "TruncateTable", None),
            getattr(exp, "Grant", None),
            getattr(exp, "Revoke", None),
            getattr(exp, "Command", None),
        ]
        if node is not None
    )


    def __init__(self, dialect:str = ""):
        self.dialect = dialect or None
    
    def validate(self,sql:str) -> list[ValidationResult]:
        results = []
        # Parse + syntax check
        try:
            statements = sqlglot.parse(
                sql, dialect = self.dialect, error_level = sqlglot.ErrorLevel.RAISE
            )
        except sqlglot.errors.ParseError as e:
            return [ValidationResult(False,"static","syntax", f"SQL syntax error:{e}")]
        # single statement only
        real = [s for s in statements if s and str(s).strip()]
        if len(real) !=1:
            return [ValidationResult(False,"static","single_statement",f"Expected 1 statement, got {len(real)}.")]
        
        ast = real[0]

        # Must be SELECT at root
        if not isinstance(ast,(exp.Select,exp.Union, exp.Intersect,exp.Except,exp.With)):
            return [ValidationResult(False,"static","read-only", f"Root is {type(ast).__name__}. not SELECT.")]
        
        for node in ast.walk():
            if isinstance(node,self.dangerous_patterns):
                return [ValidationResult(False,"static","dangerous_node", f"Dangerous operation in AST",)]
        
        stripped = re.sub(r"'[^']*'|\"[^\"]*\"", "''", sql)
        if re.search(r";\s*\S",stripped):
            return [ValidationResult(False,"static","stacked_queries","Semicolon followed by additional statements detected.")]                  
        
        return [ValidationResult(True,"static","all","OK")]

class SchemaValidator:
    def __init__(self, schema : dict[str,list[str]],dialect: str = ""):
        self.schema = {t.lower(): {c.lower() for c in cols} for t, cols in schema.items()}
        self.dialect = dialect or None

    def validate(self, sql: str) -> list[ValidationResult]:
        try:
            ast = sqlglot.parse_one(sql, dialect = self.dialect)
        except Exception as e:
            return [ValidationResult(False,"schema","syntax",f"Schema validation error: {e}")]
        
        cte_names = set()
        with_expr = ast.args.get("with")
        if with_expr:
            for cte in with_expr.find_all(exp.CTE):
                if cte.alias:
                    cte_names.add(cte.alias.lower())
        alias_map = {}
        base_tables = set()

        for table in ast.find_all(exp.Table):
            table_name = table.name.lower() if table.name else None
            if not table_name:
                continue

            if table_name not in cte_names:
                base_tables.add(table_name)
            
            alias = table.alias
            if alias:
                alias_map[alias.lower()] = table_name
            alias_map[table_name]= table_name

        unknown_tables = [t for t in base_tables if t not in self.schema]
        if unknown_tables:
            return [ValidationResult(False,"schema","tables",f"Unknown tables: {sorted(unknown_tables)}")] 
        
        single_table = next(iter(base_tables)) if len(base_tables) == 1 else None

        column_errors = []

        select_aliases = set()
        select_node = ast.find(exp.Select)
        if select_node:
            for expr in select_node.expressions:
                alias = expr.alias
                if alias:
                    select_aliases.add(alias.lower())

        for col in ast.find_all(exp.Column):
            col_name = col.name.lower() if col.name else None
            qualifier = col.table.lower() if col.table else None

            if not col_name or col_name == "*" or col_name in select_aliases:
                continue

            if qualifier:
                resolved_table = alias_map.get(qualifier)
                if not resolved_table:
                    column_errors.append(f"Unknown table alias: '{qualifier}' for column '{col_name}'")
                    continue
                if resolved_table in self.schema and col_name not in self.schema[resolved_table]:
                    column_errors.append(f"Unknown column: '{col_name}' does not exist in table '{resolved_table}'")
            else:
                if single_table:
                    if col_name not in self.schema.get(single_table,set()):
                        column_errors.append(f"Unknown column: '{col_name}' does not exist in table '{single_table}'")
                else:
                    candidate_tables = [t for t in base_tables if col_name in self.schema.get(t,set())]
                    if len(candidate_tables) == 0:
                        column_errors.append(f"Unqualified column '{col_name}' not found in any referenced table.")
                    elif len(candidate_tables) > 1:
                        column_errors.append(f"Ambiguous unqualified column '{col_name}' found in {candidate_tables}")
        if column_errors:
            return [ValidationResult(False,"schema","columns", "; ".join(column_errors))]
        return [ValidationResult(True,"schema","all","OK")]
    
class LogicalValidator:
    def validate(self,question: str, sql: str) -> list[ValidationResult]:
        q = question.lower().strip()
        s= sql.lower().strip()

        errors = []
        # top N checks
        if "top 5" in q and "limit 5" not in s:
            errors.append("Question asks for top 5, but SQL does not contain LIMIT 5.")

        if "top 10" in q and "limit 10" not in s:
            errors.append("Question asks for top 10, but SQL does not contain LIMIT 10.")

        # count checks
        if "how many" in q and "count(" not in s:
            errors.append("Question asks for a count, but SQL does not use COUNT().")

        # total checks
        if "total" in q and "sum(" not in s and "count(" not in s:
            errors.append("Question asks for a total, but SQL does not use SUM() or COUNT().")

        # average checks
        if "average" in q and "avg(" not in s:
            errors.append("Question asks for an average, but SQL does not use AVG().")

        # average order value checks
        if "average order value" in q:
            if "avg(" in s and "sum(" not in s:
                errors.append(
                    "Average order value likely incorrect: expected SUM(...) per order first, "
                    "then AVG(order_total)."
                )

        # never / not placed checks
        if "never placed an order" in q or "have not placed an order" in q:
            if "left join" not in s and "not exists" not in s:
                errors.append(
                    "Question asks for customers with no orders, but SQL does not use LEFT JOIN ... IS NULL or NOT EXISTS."
                )

        # highest / lowest checks
        if "highest" in q or "top" in q:
            if "order by" not in s or "desc" not in s:
                errors.append("Question asks for highest/top values, but SQL may not sort in descending order.")

        if "lowest" in q:
            if "order by" not in s or "asc" not in s:
                errors.append("Question asks for lowest values, but SQL may not sort in ascending order.")

        if errors:
            return [ValidationResult(False, "logical", "semantic", "; ".join(errors))]

        return [ValidationResult(True, "logical", "all", "OK")] 


class RBACValidator:
    def __init__(self,schema:dict[str,list[str]],role_permissions: dict, dialect: str = ""):
        self.schema = {t.lower(): {c.lower() for c in cols} for t, cols in schema.items()}
        self.role_permissions = role_permissions
        self.dialect = dialect or None
        
    def validate(self, sql:str, user_role :str) -> list[ValidationResult]:
        if user_role not in self.role_permissions:
            return [ValidationResult(False,"rbac","role",f"Unknown user role: {user_role}")]
        
        try:
            ast = sqlglot.parse_one(sql,dialect=self.dialect)
        except Exception as e:
            return [ValidationResult(False,"rbac","syntax",f"RBAC validation error: {e}")]
        
        permissions = self.role_permissions[user_role]

        alias_map ={}
        base_tables = set()
        cte_names = set()
        with_expr = ast.args.get("with")
        if with_expr:
            for cte in with_expr.find_all(exp.CTE):
                if cte.alias:
                    cte_names.add(cte.alias.lower())

        for table in ast.find_all(exp.Table):
            table_name = table.name.lower() if table.name else None
            if not table_name or table_name in cte_names:
                continue
            base_tables.add(table_name)
            alias = table.alias
            if alias:
                alias_map[alias.lower()] = table_name
            alias_map[table_name] = table_name
        for table in base_tables:
            if table not in permissions:
                return [ValidationResult(False,"rbac","table",f"Role '{user_role}' does not have access to table '{table}'")]
        select_node = ast.find(exp.Select)
        if select_node:
            for expr in select_node.expressions:
                for col_node in expr.find_all(exp.Column):
                    col_name = col_node.name.lower() if col_node.name else None
                    qualifier = col_node.table.lower() if col_node.table else None

                    if not col_name or col_name == "*":
                        continue
                    if qualifier:
                        resolved_table = alias_map.get(qualifier)
                        if not resolved_table or resolved_table not in permissions:
                            continue
                        allowed_cols = permissions[resolved_table]
                        if allowed_cols != "*" and col_name not in {c.lower() for c in allowed_cols}:
                            return [ValidationResult(False,"rbac","column",f"Role '{user_role}' does not have access to column '{col_name}' in table '{resolved_table}'")]
        return [ValidationResult(True,"rbac","all","OK")]

class ValidationPipeline:
    def __init__(self, schema: dict[str,list[str]],role_permissions: dict, dialect:str = ""):
        self.sql_cleaner = SQLCleaner()
        self.static_validator = StaticValidator(dialect=dialect)
        self.schema_validator = SchemaValidator(schema=schema,dialect=dialect)
        self.logical_validator = LogicalValidator()
        self.rbac_validator = RBACValidator(schema=schema,role_permissions=role_permissions,dialect=dialect)
                                            
    def validate(self, question: str, sql: str, user_role: str) -> dict:
        cleaned_sql = self.sql_cleaner.clean(sql)
        checks=[]
        static_checks = self.static_validator.validate(cleaned_sql)
        checks.extend(static_checks)
        if any(not c.passed for c in static_checks):
            return {
                "passed":False,
                "sql":cleaned_sql,
                "checks": checks,
                "errors":[c.message for c in checks if not c.passed]
                }
        
        schema_checks = self.schema_validator.validate(cleaned_sql)
        checks.extend(schema_checks)
        if any(not c.passed for c in schema_checks):
            return {
                "passed":False,
                "sql":cleaned_sql,
                "checks": checks,
                "errors":[c.message for c in checks if not c.passed]
            }
        logical_checks = self.logical_validator.validate(question, cleaned_sql)
        checks.extend(logical_checks)
        if any(not c.passed for c in logical_checks):
            return {
                "passed":False,
                "sql":cleaned_sql,
                "checks": checks,
                "errors":[c.message for c in checks if not c.passed]
                }      

        rbac_checks = self.rbac_validator.validate(cleaned_sql, user_role)                                                  
        checks.extend(rbac_checks)
        if any(not c.passed for c in rbac_checks):
            return {
                "passed":False,
                "sql":cleaned_sql,
                "checks": checks,
                "errors":[c.message for c in checks if not c.passed]
            }
        return {
            "passed":True,
            "sql":cleaned_sql,
            "checks": checks,
            "errors":[]
        }
    
class SafeSQLExecutor:
    def __init__(self, db_url:str):
        self.engine = create_engine(db_url, pool_pre_ping=True)

    def execute(self, sql: str, max_rows: int = 100) -> dict:
        try:
            with self.engine.connect() as conn:
                    result = conn.execute(text(sql))
                    rows = result.fetchmany(max_rows)

                    return {
                        "passed" : True,
                        "rows": [dict(row._mapping) for row in rows],
                        "row_count": len(rows),
                        "error":None
                    }
        except Exception as e:
                return {
                    "passed": False,
                    "rows": [],
                    "row_count":0,
                    "error": str(e)
                }





                                                                                          
        



    

