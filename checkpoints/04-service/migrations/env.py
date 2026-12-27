from alembic import context

from wiki.database import Base, engine_from_env

engine = engine_from_env()
try:
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=Base.metadata)
        with context.begin_transaction():
            context.run_migrations()
finally:
    engine.dispose()
