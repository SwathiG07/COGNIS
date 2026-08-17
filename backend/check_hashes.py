import os
import sys
import asyncio
from fastapi.testclient import TestClient

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.main import app
from app.db.models import engine
from sqlalchemy import text

client = TestClient(app)

async def check_hashes():
    # Create project
    res = client.post("/api/v1/projects", json={"name": "Hash Test", "description": "Hash checking"})
    assert res.status_code == 200, res.text
    project_id = res.json()["id"]

    # Write test CSVs
    with open("test1.csv", "w") as f:
        f.write("target\n1\n0")
    with open("test2.csv", "w") as f:
        f.write("target\n1\n0\n1")

    hashes = []

    # Upload test1
    with open("test1.csv", "rb") as f:
        res = client.post(f"/api/v1/projects/{project_id}/datasets", data={"target_column": "target"}, files={"file": ("test1.csv", f, "text/csv")})
    ds1 = res.json()["id"]

    # Upload test2
    with open("test2.csv", "rb") as f:
        res = client.post(f"/api/v1/projects/{project_id}/datasets", data={"target_column": "target"}, files={"file": ("test2.csv", f, "text/csv")})
    ds2 = res.json()["id"]

    # Upload test1 again
    with open("test1.csv", "rb") as f:
        res = client.post(f"/api/v1/projects/{project_id}/datasets", data={"target_column": "target"}, files={"file": ("test1_again.csv", f, "text/csv")})
    ds3 = res.json()["id"]

    # Get hashes directly from db
    async with engine.begin() as conn:
        for ds in [ds1, ds2, ds3]:
            result = await conn.execute(text(f"SELECT dataset_hash FROM datasets WHERE id='{ds}'"))
            row = result.fetchone()
            hashes.append(row[0])

    print("--- HASH RESULTS ---")
    print(f"Dataset 1 (test1.csv): {hashes[0]}")
    print(f"Dataset 2 (test2.csv): {hashes[1]}")
    print(f"Dataset 3 (test1.csv again): {hashes[2]}")

    if hashes[0] == hashes[2]:
        print("MATCH: Uploading same file twice yields identical hash.")
    else:
        print("FAIL: Same file gave different hashes.")

    if hashes[0] != hashes[1]:
        print("MATCH: Different files yield different hashes.")
    else:
        print("FAIL: Different files gave same hash.")

if __name__ == "__main__":
    asyncio.run(check_hashes())
