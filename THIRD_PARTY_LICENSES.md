# Third-Party Datasets & Executable Environments

The MuddleBench evaluation harness and construction codebase in this repository are released under the **Apache-2.0** license (`LICENSE`).

MuddleBench benchmark items are derived from publicly released research benchmarks, and Route 3 execution downloads pinned upstream environments directly from their official repositories. Users must comply with the upstream license of each source dataset:

| Source Benchmark | Route | Upstream Repository / Dataset | License |
| :--- | :--- | :--- | :--- |
| **MuDoCo-QR** | Route 1 | `apple/ml-cread` + `facebookresearch/mudoco` | Code: Apache-2.0 / MIT; Dialogues: **CC BY-NC 4.0** |
| **HammerBench** | Route 1, Route 2 | `MadeAgents/HammerBench` | **CC BY 4.0** |
| **GECOR** | Full (5,383) | `terryqj0107/GECOR` | **MIT** |
| **SGD (DSTC8)** | Route 2 | `google-research-datasets/dstc8-schema-guided-dialogue` | **CC BY-SA 4.0** |
| **When2Call** | Route 2 | `nvidia/When2Call` | **CC BY 4.0** |
| **BFCL (v3 / v4)** | Route 2, Route 3 | `ShishirPatil/gorilla` (`6ea57973c7a6097fd7c5915698c54c17c5b1b6c8`) | **Apache-2.0** |
| **LHAW** | Route 2 | `ScaleAI/lhaw` | **Apache-2.0** |
| **τ²-bench** | Route 3 | `sierra-research/tau2-bench` (`b7ea9074c1cba482b30687fecdb5c8425fd6f619`) | **MIT** |

Each exported item in MuddleBench retains its upstream `benchmark.name` so users requiring commercial-only subsets can filter out `mudoco_qr` (CC BY-NC 4.0) or share-alike subsets (`sgd`, CC BY-SA 4.0).
