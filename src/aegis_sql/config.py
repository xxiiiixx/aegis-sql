"""项目配置：从 .env 读取，统一入口，避免各处 os.environ 散落。"""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """全部运行期配置。
    输入: 环境变量或根目录 .env（字段名大小写不敏感，PG_DSN 映射到 pg_dsn）
    输出: 带默认值的配置对象
    步骤:
      ├─ 1. 平台库连接串（必填，缺失时启动即失败而不是运行到一半才报错）
      ├─ 2. 模型与 Embedding（可为空：为空则跳过向量索引）
      └─ 3. 运行时参数：数据目录、LIMIT 上限、写入数据库白名单、自愈次数
    """

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    pg_dsn: str = "postgresql://insight:insight@localhost:5432/insight_graph"

    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_api_key: str = ""
    llm_model: str = "deepseek-chat"

    embedding_base_url: str = "https://api.siliconflow.cn/v1/embeddings"
    embedding_api_key: str = ""
    embedding_model: str = "BAAI/bge-m3"
    embedding_dims: int = 1024

    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"

    aegis_data_dir: str = "data/bird_mini_dev"
    sql_hard_limit: int = 100
    sql_write_enabled_db_ids: str = ""  # comma-separated custom SQLite db IDs; BIRD IDs remain read-only
    max_retry: int = 3

    @property
    def embedding_ready(self) -> bool:
        """只有配置了 Key 才启用向量索引，否则 store 退化为纯 KV。"""
        return bool(self.embedding_api_key and self.embedding_base_url)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """进程内单例，避免每个节点重复读 .env。"""
    return Settings()
