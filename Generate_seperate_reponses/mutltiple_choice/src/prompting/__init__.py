from prompting.data_utils import (
    AGNewsProcessor,
    AmazonProcessor,
    BaseProcessor,
    SST2Processor,
    TRECProcessor,
)
from prompting.models import (
    GenerationOutput,
    GPT2Wrapper,
    GPT3Wrapper,
    OllamaWrapper,
    PromptTooLongError,
)
from prompting.strategies import (
    BaseStrategy,
    BestOfKStrategy,
    BestPermStrategy,
    GlobalEntropyOrderingStrategy,
    MaxEntropyStrategy,
    OracleStrategy,
    RandomClassBalancedStrategy,
    RandomStrategy,
    PATEStrategy,
    PACWorldsStrategy,
)

PROCESSORS = {
    "sst-2": SST2Processor,
    "agnews": AGNewsProcessor,
    "trec": TRECProcessor,
    "amazon": AmazonProcessor,
}

STRATEGIES = {
    "random": RandomStrategy,
    "random-class-balanced": RandomClassBalancedStrategy,
    "best-perm": BestPermStrategy,
    "best-of-k": BestOfKStrategy,
    "max-entropy": MaxEntropyStrategy,
    "oracle": OracleStrategy,
    "global-entropy-ordering": GlobalEntropyOrderingStrategy,
    "pate": PATEStrategy,
    "pac-worlds": PACWorldsStrategy,
}
MODELS = {"gpt2": GPT2Wrapper, "gpt3": GPT3Wrapper, "ollama": OllamaWrapper}