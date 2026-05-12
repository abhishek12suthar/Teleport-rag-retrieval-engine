"""
Technical corpus for the RAG retrieval engine.

Ten paragraphs covering GCP infrastructure, distributed systems, and cloud
architecture — the knowledge base that both retrieval strategies query against.
"""

CORPUS = [
    {
        "id": "chunk_001",
        "title": "Horizontal Scaling and Load Balancing at Peak Traffic",
        "text": (
            "Horizontal scaling is the primary strategy for handling peak load in distributed cloud systems. "
            "Google Cloud's managed instance groups automatically scale the number of VM instances based on "
            "CPU utilization, request count, or custom Cloud Monitoring metrics. A global Cloud Load Balancer "
            "distributes incoming traffic across these instances using round-robin and least-connections "
            "algorithms, ensuring no single node becomes a bottleneck. During traffic spikes, the autoscaler "
            "provisions new instances within 60–90 seconds by leveraging pre-warmed instance pools, maintaining "
            "sub-100 ms response times even at 10× normal traffic volumes. Cooldown periods prevent thrashing "
            "during volatile load patterns."
        ),
    },
    {
        "id": "chunk_002",
        "title": "Cloud Pub/Sub for Asynchronous Peak Load Buffering",
        "text": (
            "Google Cloud Pub/Sub provides a fully managed messaging service that decouples producers from "
            "consumers, acting as an elastic buffer during sudden traffic surges. When inbound request rates "
            "exceed downstream processing capacity, messages are durably queued in Pub/Sub topics and consumed "
            "at a controlled, back-pressure-aware rate by subscriber workers. This pattern prevents cascading "
            "failures across service boundaries during peak load events. Dead-letter topics capture "
            "unprocessable messages for forensic analysis, and subscription filters enable priority-based "
            "routing so latency-sensitive workloads are processed ahead of batch jobs. Message retention "
            "policies of up to seven days provide a replay buffer for disaster recovery scenarios."
        ),
    },
    {
        "id": "chunk_003",
        "title": "Cloud Spanner and Strict Serializability",
        "text": (
            "Cloud Spanner provides externally consistent, globally distributed ACID transactions using "
            "TrueTime — Google's globally synchronized atomic-clock API that bounds clock uncertainty to "
            "within ±7 ms. It guarantees strict serializability: every transaction appears to execute "
            "atomically in a globally consistent order, eliminating the read-your-own-write and "
            "stale-read anomalies common in distributed databases. Spanner achieves this by using "
            "multi-Paxos consensus across synchronous data replicas in multiple geographic regions, "
            "effectively sidestepping the consistency–availability trade-off described in the CAP theorem "
            "for partition-tolerant systems. For read-only transactions, bounded-staleness reads allow "
            "applications to tune consistency against latency by reading slightly stale replica data."
        ),
    },
    {
        "id": "chunk_004",
        "title": "Bigtable Eventual Consistency and Replication",
        "text": (
            "Cloud Bigtable is a wide-column NoSQL store optimised for high-throughput, low-latency "
            "workloads such as time-series data and ML feature serving. In multi-cluster configurations, "
            "Bigtable replicates writes asynchronously across clusters, operating under an eventual "
            "consistency model: a read immediately following a write may return stale data until the "
            "replication lag — typically under 60 seconds — resolves. Applications requiring strong "
            "consistency must pin all reads and writes to a single cluster, sacrificing geo-distribution "
            "benefits. Bigtable uses lexicographic row-key ordering and LSM-tree compaction (SSTables) "
            "to deliver single-digit millisecond read latency at petabyte scale, making it the backing "
            "store for Google Search and Gmail."
        ),
    },
    {
        "id": "chunk_005",
        "title": "IAM and Workload Identity for Microservice Authentication",
        "text": (
            "Google Cloud IAM uses a hierarchical resource model — Organisation → Folder → Project → "
            "Resource — to enforce least-privilege access at every layer. Within GKE clusters, Workload "
            "Identity binds a Kubernetes ServiceAccount to a GCP Service Account, eliminating the need "
            "to manage long-lived JSON key files in pod environments. Each microservice acquires a "
            "short-lived OIDC token that is automatically rotated every hour, and access to Cloud APIs "
            "is governed by IAM roles attached to the service account. Service-to-service authentication "
            "is enforced by Cloud Endpoints or Apigee, which validate signed JWT tokens on every "
            "inbound request and reject calls lacking the required audience claim."
        ),
    },
    {
        "id": "chunk_006",
        "title": "Anthos Service Mesh and mTLS Zero-Trust Networking",
        "text": (
            "Anthos Service Mesh (built on Istio) provides transparent mutual TLS (mTLS) between "
            "microservices running in GKE without any application code changes. Every service sidecar "
            "(Envoy proxy) automatically negotiates X.509 certificates issued by the mesh certificate "
            "authority, ensuring all east–west traffic is encrypted, authenticated, and authorised. "
            "PeerAuthentication policies enforce STRICT mTLS across namespaces, while AuthorizationPolicy "
            "resources specify which service identities may call which HTTP methods and paths — "
            "implementing a zero-trust network model. The mesh also injects distributed tracing "
            "headers, forwarding spans to Cloud Trace for cross-service latency root-cause analysis."
        ),
    },
    {
        "id": "chunk_007",
        "title": "Cloud Monitoring, SLOs, and Error Budget Alerting",
        "text": (
            "Google Cloud Monitoring provides a full-stack observability platform integrating metrics, "
            "logs, and traces in a unified interface. SLOs are defined in terms of request success rate "
            "and latency percentiles (p50, p95, p99), and error budgets are tracked against rolling "
            "28-day compliance windows. Multi-burn-rate alert policies fire PagerDuty pages when the "
            "error budget is being consumed faster than sustainable — for example, a 14× burn rate "
            "over one hour indicates an active incident. Cloud Profiler performs continuous CPU and "
            "heap profiling in production with under 1% overhead, enabling engineers to identify hot "
            "code paths without synthetic load tests. Log-based metrics transform structured JSON log "
            "entries into custom counters and distributions visible alongside infrastructure metrics."
        ),
    },
    {
        "id": "chunk_008",
        "title": "Cloud Dataflow and Stream Processing Pipelines",
        "text": (
            "Cloud Dataflow is a fully managed Apache Beam runner for both bounded batch and unbounded "
            "streaming data pipelines. It auto-scales worker pools using Horizontal Runner Autoscaling "
            "and applies dynamic work rebalancing to eliminate straggler tasks. Windowing functions — "
            "tumbling, sliding, and session windows — aggregate events over configurable time intervals, "
            "while watermarks allow late-arriving data to be included up to a configurable allowed "
            "lateness threshold before a window is finalised. Dataflow Shuffle offloads the shuffle "
            "phase to managed infrastructure, reducing worker memory pressure by up to 80 percent. "
            "Direct integration with BigQuery via the Storage Write API enables sub-second streaming "
            "inserts, making Dataflow the backbone of real-time analytics dashboards and fraud-detection "
            "pipelines at Google scale."
        ),
    },
    {
        "id": "chunk_009",
        "title": "GKE Cluster Autoscaler and Resource Bin-Packing",
        "text": (
            "GKE Cluster Autoscaler monitors pending pod scheduling events and automatically adjusts "
            "node pool sizes to eliminate unschedulable workloads. Node Auto-Provisioning extends this "
            "by dynamically creating new node pools with machine types that best fit the resource "
            "requests of pending pods — for example, spinning up A100-GPU nodes for ML inference jobs. "
            "The default scheduler uses a bin-packing strategy (Best-Fit Decreasing) to maximise "
            "resource utilisation while honouring pod affinity, anti-affinity, taint/toleration, and "
            "topology-spread constraints. Vertical Pod Autoscaler analyses historical CPU and memory "
            "utilisation and recommends right-sized resource requests, preventing both over-provisioning "
            "waste and OOMKill-induced pod restarts."
        ),
    },
    {
        "id": "chunk_010",
        "title": "Cloud CDN, Edge Caching, and Global Latency Reduction",
        "text": (
            "Cloud CDN leverages Google's globally distributed Points of Presence (PoPs) to cache "
            "content close to end users, reducing origin load and network latency by up to 80 percent. "
            "Cache keys are configurable across HTTP headers, query parameters, and cookies, enabling "
            "fine-grained cache segmentation for personalised content. Cache fill requests traverse "
            "Google's private backbone fibre rather than the public internet, minimising cache-miss "
            "latency. Signed URLs and Signed Cookies protect premium assets by attaching "
            "cryptographically verified, time-limited access tokens that Cloud CDN validates at the "
            "edge without an origin round-trip. Automatic Brotli and gzip compression reduces "
            "text-based payload sizes by up to 70 percent, improving Time-to-First-Byte on "
            "content-heavy pages."
        ),
    },
]
