#!/usr/bin/env python3
"""
PostgreSQL Database Setup Script for DocCheck

Usage:
    python setup_postgres.py          # Setup with default credentials
    python setup_postgres.py --create # Create database if not exists
    python setup_postgres.py --drop   # Drop all tables
"""

import argparse
import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from sqlalchemy import create_engine, text


def create_database_if_not_exists():
    """Create the database if it doesn't exist"""
    from src.common.core.config import get_config
    
    config = get_config()
    db_config = config.database
    
    # Connect to postgres database to create our database
    admin_url = f"postgresql://{db_config.username}:{db_config.password}@{db_config.host}:{db_config.port}/postgres"
    
    engine = create_engine(admin_url)
    
    with engine.connect() as conn:
        # Check if database exists
        result = conn.execute(text(
            f"SELECT 1 FROM pg_database WHERE datname = '{db_config.name}'"
        ))
        exists = result.scalar()
        
        if not exists:
            conn.execute(text(f"CREATE DATABASE {db_config.name}"))
            print(f"✅ Database '{db_config.name}' created!")
        else:
            print(f"ℹ️  Database '{db_config.name}' already exists")
    
    engine.dispose()


def setup_tables():
    """Setup database tables"""
    from src.common.database_service.postgres_service import setup_database_sync
    
    print("🔧 Creating database tables...")
    service = setup_database_sync()
    print("✅ Database tables created successfully!")


def drop_tables():
    """Drop all database tables"""
    from src.common.database_service.postgres_service import setup_database_sync
    
    print("⚠️  Dropping all database tables...")
    service = setup_database_sync()
    service.drop_tables()
    print("✅ All tables dropped!")


def main():
    parser = argparse.ArgumentParser(description="PostgreSQL Database Setup for DocCheck")
    parser.add_argument("--create", action="store_true", help="Create database if not exists")
    parser.add_argument("--drop", action="store_true", help="Drop all tables")
    parser.add_argument("--setup", action="store_true", help="Setup tables")
    
    args = parser.parse_args()
    
    print("=" * 50)
    print("PostgreSQL Database Setup for DocCheck")
    print("=" * 50)
    
    if args.create:
        create_database_if_not_exists()
    
    if args.drop:
        drop_tables()
    
    if args.setup:
        setup_tables()
    
    if not any([args.create, args.drop, args.setup]):
        # Default: run both
        create_database_if_not_exists()
        setup_tables()
    
    print("\n📝 Environment variables to set:")
    print("   DB_HOST=localhost")
    print("   DB_PORT=5432")
    print("   DB_USER=doccheck")
    print("   DB_PASSWORD=your_secure_password")
    print("   DB_NAME=doccheck")


if __name__ == "__main__":
    main()
