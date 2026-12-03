import transformers

# 2: openpi scaling restored (no image `/ sqrt(d)` in PaliGemma, no `* sqrt(d)` in GemmaModel.forward)
REPLACE_REVISION = 2


def check_whether_transformers_replace_is_installed_correctly():
    return transformers.__version__ == "5.2.0"
