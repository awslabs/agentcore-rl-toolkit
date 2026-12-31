from pydantic import BaseModel, ConfigDict, Field

from search_agent.livebrowsecomp.tasks import decrypt


class InvocationRequest(BaseModel):
    """One LiveBrowseComp task. With `encrypted`, question and gold are the dataset's ciphertext (tasks.py), decrypted
    here, in memory."""

    model_config = ConfigDict(populate_by_name=True)

    question: str
    gold: str = ""  # the reference answer, for the judge
    encrypted: bool = False
    config: dict = Field(alias="_config")  # model_id, and base_url (OpenAI-compatible) or bedrock_fields (Bedrock)

    def model_post_init(self, _):
        if self.encrypted:
            self.question, self.gold, self.encrypted = decrypt(self.question), decrypt(self.gold), False
