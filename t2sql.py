import re

import requests
import psycopg
from typing import Dict,List,Tuple

DB_DSN = "host=localhost port=5432 dbname=text2sql user=text2sql_ro password=StrongPass123!"
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3:latest"


FORBIDDEN_KEYS = re.compile( r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|REPLACE|GRANT|REVOKE|VACUUM|ANALYZE)\b",
                            re.IGNORECASE,)

def extract_schema(conn) -> str:
    schemas = ("core","sales","inventory","ref")
    lines: List[str] = ["Database schema (PostgreSQL):"]

    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT table_schema,table_name,column_name,data_type
            FROM information_schema.columns
            WHERE table_schema = ANY(%s)
            ORDER BY table_schema, table_name, ordinal_position
            """,
                    (list(schemas),),
                )
        rows = cur.fetchall()
        tables: Dict[Tuple[str,str],List[Tuple[str,str]]] = {}
        for s,t,c,dt in rows:
            tables.setdefault((s,t),[]).append((c,dt))

        for (s,t), cols in tables.items():
            col_str = ",".join([f"{c} ({dt})" for c , dt in cols])
            lines.append(f" - {s}.{t}:{col_str}")
        lines.append("Rules: Use ONLY these tables/columns.Use schema-qualified names only.")
        return "\n".join(lines)
    
def clean_and_validate_sql(sql:str) ->str:
        sql = sql.strip()
        sql = sql.replace("``` sql", "").replace("```","").strip()

        if not sql.lower().startswith("select"):
            raise ValueError("Only SELECT statements are allowed.")
        if FORBIDDEN_KEYS.search(sql):
            raise ValueError("Forbidden SQL keywords detected.")
        if ";" in sql[:-1]:
            raise ValueError("Multiple statements detected.")
        return sql

def ollama_generate_sql(question:str, schema_text:str) -> str:
    prompt = f"""
You are a PostgreSQL Text-to-SQL generator.
Hard rules:
- Output ONLY the SQL query, no explanations.
- Use only the tables and columns from the provided schema.
- Always schema-qualify table and column names.
- Must be read-only: SELECT only.

    {schema_text}

    User question: {question}

    SQL:
    """.strip()
    r = requests.post(
        OLLAMA_URL,
        json={
            "model":OLLAMA_MODEL,
            "prompt": prompt,
            "stream":False,
            "options":{ "temperature":0}},
        timeout=120,)
    r.raise_for_status()
    return (r.json().get("response") or "").strip()

def run_query(conn,sql:str):
    with conn.cursor() as cur:
        cur.execute(sql)
        cols =[d.name for d in cur.description] if cur.description else []
        rows =cur.fetchall()
    return cols,rows

def ollama_explain_sql(question: str, schema_text: str, sql:str) -> str:
    prompt = f"""
    Explain the SQL query in 3-5 sentences. Focus on how it answers the user's question and how it uses the schema.
    Mention:
- Which tables and columns are used and why.
- How the query structure (joins, filters, aggregations) relates to the question.
- what the result shows
Do not rewrite the SQL.

Schema:
{schema_text}
User question: {question}
SQL:
{sql}
Explanation:
    """.strip()
    r = requests.post(
        OLLAMA_URL,
        json={
            "model":OLLAMA_MODEL,
            "prompt": prompt,
            "stream":False,
            "options":{ "temperature":0}},
        timeout=120,)
    r.raise_for_status()
    return (r.json().get("response") or "").strip()

def main():
    question = input("Enter your question: ").strip()
    if not question:
        print("Question cannot be empty.")
        return
    with psycopg.connect(DB_DSN) as conn:
        schema_text = extract_schema(conn)
        sql = ollama_generate_sql(question,schema_text)

        print("\nGenerated SQL:")
        print(sql)

        sql = clean_and_validate_sql(sql)

        cols,rows = run_query(conn,sql)
        print("\nQuery Results:")
        print(cols)
        print("\nExplanation:")
        print(ollama_explain_sql(question,schema_text,sql))
        for r in rows[:50]:
            print(r)
if __name__ == "__main__":
    main()


 
     

          
          
     