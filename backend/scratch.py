import asyncio
import json
import sqlite3
from sqlalchemy import select
from app.db.models import PipelineRun, Dataset, get_db
from app.agents.nodes.explainer_node import explainer_node

async def run_test():
    try:
        db_gen = get_db()
        db = await anext(db_gen)
        
        result = await db.execute(select(PipelineRun).where(PipelineRun.id=='69736b2f-e035-4fae-b724-eea7add7c104'))
        run = result.scalar_one()
        
        d_result = await db.execute(select(Dataset).where(Dataset.id==run.dataset_id))
        dataset = d_result.scalar_one()
        
        best_model = dataset.best_model_json if dataset.best_model_json else None
        
        state = {
            'pipeline_status': 'running',
            'best_model': best_model,
            'target_column': 'Survived',
            'task_type': 'binary_classification',
            'optimized_ready_path': 'data/optimized.parquet',
            'training_ready_path': 'data/training.parquet',
            'errors': [],
            'events': []
        }
        
        print('Testing Explainer Node...')
        res = await explainer_node(state)
        print('Explainer Errors:', res.get('errors'))
        
        from app.agents.nodes.executive_summary_node import executive_summary_node
        print('Testing Executive Summary Node...')
        res2 = await executive_summary_node(res)
        print('Exec Errors:', res2.get('errors'))
        
    except Exception as e:
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    asyncio.run(run_test())
