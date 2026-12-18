"""Compare stopping policies on eight fictional passages, without any downloads."""
from stopret.data import Dataset, Example
from stopret.features import build_table
from stopret.policies import fixed_scores, oracle_stops, stop_hops, to_matrix
from stopret.trajectory import IterativeRetriever, RetrievalConfig


def main() -> None:
    passages = [
        ("Lena Voss", "Lena Voss plays the cello at the conservatory."),
        ("Nika Rao", "Nika Rao grew up in Birchhaven, a seaside settlement."),
        ("Birchhaven", "Birchhaven displays a lantern on its flag."),
        ("Heraldry", "An emblem is a design used to represent a group."),
        ("North Market", "Fresh pears are sold at the market every Saturday."),
        ("Kiln", "A kiln fires pottery at very high temperatures."),
        ("Arden Canal", "The Arden Canal links two lakes."),
        ("Copper Clock", "The Copper Clock was built in 1890."),
    ]
    questions = [
        Example("instrument", "What instrument does Lena Voss play?", "cello", [0]),
        Example("emblem", "What emblem represents the place where Nika Rao grew up?", "lantern", [1, 2]),
        Example("clock", "When was the timepiece made?", "1890", [7]),
    ]
    titles, texts = zip(*passages)
    dataset = Dataset("tiny-corpus", list(titles), list(texts), questions)
    config = RetrievalConfig(k=2, max_hops=3)
    table = build_table(IterativeRetriever(dataset, config))

    sufficient = to_matrix(table, "sufficient", config.max_hops).astype(bool)
    coverage = to_matrix(table, "cov", config.max_hops)
    fixed = stop_hops(fixed_scores(len(questions), config.max_hops, hops=2), tau=0.5)
    heuristic = stop_hops(coverage, tau=0.7)
    oracle = oracle_stops(sufficient)

    print("question\tfixed-2\tcoverage-0.7\toracle\tfirst-sufficient")
    for i, question in enumerate(questions):
        first = int(oracle[i]) if sufficient[i].any() else "never"
        print(f"{question.qid}\t{fixed[i]}\t{heuristic[i]}\t{oracle[i]}\t{first}")


if __name__ == "__main__":
    main()
