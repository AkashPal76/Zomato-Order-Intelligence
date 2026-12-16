from app.support import Retriever


def split_policy(text, size=300):
    if len(text) <= size:
        return [text]
    cut = text.rfind(" ", 0, size + 1)
    cut = cut if cut > 0 else size
    return [text[:cut]] + split_policy(text[cut:].lstrip(), size)


if __name__ == "__main__":
    r = Retriever(chroma=True, rebuild=True)
    print("Collection count:", r.collection.count(), "dimension:", r.X.shape[1])
    print("Filtered refund:", r.dense("refund cancelled order", category="RF"))
