# Farm satellite monitoring and interactive chat

Research and implementation plan · December 5, 2026

## Pilot outcome

A grower enters coordinates, confirms one or more field boundaries, and selects **Follow farm**. The app backfills usable satellite observations, updates the fields as new imagery becomes available, and flags changes worth scouting. The grower can ask “What changed in the north field over the last month?” and receive a dated map, a vegetation trend, the quality of the comparison, and a practical follow-up when warranted.

Start with one region, one or two crops, and roughly 20–50 consented fields across a range of sizes, shapes, and cloud conditions. These are planning assumptions. The region, crops, field boundaries, season dates, and scouting partner are inputs to Phase 0. Deliver a browser-based map and chat, on-demand comparisons, and an in-app alert inbox. Consider email once the pilot establishes that the alerts are useful.

## Comparable implementations

| Reference | What it demonstrates | Design implication |
| --- | --- | --- |
| OpenFarm | Open-source field monitoring combines Sentinel-2, weather, field history, and explainable alerts. Its published architecture uses a web map, FastAPI, PostGIS, and background processing. | Closest implementation reference. Review the ingestion and delivery boundaries before deciding what to reuse. Benchmark directly against its field workflow during discovery. [Architecture](https://github.com/superzero11/OpenFarm/blob/main/ARCHITECTURE.md) |
| EOSDA Crop Monitoring | The product guide shows field-level index maps, image dates and quality context, change prioritization, and scouting workflows. | Benchmark the path from an alert to a dated map and a specific area to scout. [Field guide](https://eos.com/user-guide/crop-monitoring/fields/) |
| Spatchat and GeoAgent | Natural-language spatial workflows can call geospatial tools and return visual results. GeoAgent documents typed tool metadata and confirmation hooks. | Use a small set of typed queries bound to the selected field. Pair each answer with the corresponding map and chart. [Spatchat](https://spatchat.org/) · [GeoAgent](https://github.com/opengeos/GeoAgent) |
| Copernicus Sentinel Hub | Its Statistical API computes polygon statistics and percentiles with a caller-defined pixel mask. | Use matched requests as an independent reference for the initial raster implementation. Keep masks, grids, and dates equivalent when comparing results. [Statistical API](https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Statistical.html) |
| OpenET and FAO WaPOR | OpenET publishes modeled field-scale evapotranspiration and a ground-based accuracy assessment. WaPOR v3 offers products at different resolutions and geographic coverage. | Add actual evapotranspiration only after the selected product's coverage, timescale, and resolution fit the pilot fields. Keep product uncertainty visible. [OpenET methods](https://etdata.org/methods/) · [OpenET validation](https://pubs.usgs.gov/publication/70250971) · [WaPOR coverage](https://www.fao.org/land-water/news/detail/WaPOR-v3-data-now-available-in-the-new-portal/) |
| NASA and IBM Prithvi-EO-2.0 | A multispectral, multitemporal Earth-observation model trained on 30 m Harmonized Landsat and Sentinel-2 imagery. | Evaluate it for a specific labeled task only after the deterministic baseline. Test whether its input resolution preserves the target features and whether it improves held-out results. [Technical report](https://ntrs.nasa.gov/citations/20240015391) |

These references cover distinct parts of the workflow. Product documentation establishes capabilities. The pilot establishes local accuracy, usefulness, and cost.

## Architecture and repository integration

```mermaid
flowchart LR
    UI[Web map and chat] --> API[Existing FastAPI app]
    API --> DB[(PostGIS fields and observations)]
    API --> CHAT[Field chat and agronomy RAG]
    CHAT --> DB
    API --> Q[Processing queue]
    S[Scheduled catalog check] --> Q
    Q --> W[Raster worker]
    W --> STAC[Sentinel-2 catalog and assets]
    W --> DB
    W --> OBJ[(Private imagery artifacts)]
    DB --> A[Change detection and alerts]
    A --> UI
    OBJ --> API
```

- Mount farm and field routers from `src/api/app.py`. Reuse authentication and agronomy retrieval. Add farm membership and field-level authorization to each request and chat tool. Existing agent memory is useful for conversation context. Store monitored fields and measured observations in PostGIS.
- Add field-monitoring application services under `src/application/services/` and implement catalog, raster, storage, and job adapters under `src/infrastructure/`. Keep geospatial processing in a separate worker process and image. Keep existing `/query` and agent callers compatible.
- Use GeoJSON and PostGIS for boundaries, Earth Search STAC and cloud-optimized GeoTIFFs for the first catalog adapter, and Rasterio/GDAL and NumPy for reproducible raster processing. Pilot on the existing AWS deployment pattern with S3, a managed PostgreSQL instance with PostGIS, SQS, and a scheduled enqueue operation. Size the worker after a throughput benchmark.
- Build a React/TypeScript web client with MapLibre. Use authenticated preview images for a small pilot. Add a tile service when interactive performance warrants it. Extend the text-only provider in `src/api/providers.py` through a dedicated field-chat adapter or additive interface for structured tool calls, image input, and streaming. Confirm the Bedrock model and region support the required features. Retain a text path backed by the same measurements.

## Field onboarding and image processing

1. **Resolve coordinates to a confirmed field.** Accept labeled latitude and longitude, center the map, then let the user draw a polygon or upload GeoJSON. A farm can contain multiple independently monitored fields. Show an area preview before activation. Validate bounds and geometry, reject unsupported shapes with a clear error, use WGS84 GeoJSON longitude/latitude order, and compute physical area in a suitable projection or geodetically. Version each boundary edit. Require confirmation for future automatically suggested boundaries. Flag narrow or small parcels based on usable interior pixels at each product resolution.
2. **Discover imagery.** Query a pinned Sentinel-2 Level-2A collection by polygon and date. Use tile cloud metadata for search triage and determine actual usability inside the field. Start with a 12-month asynchronous backfill, adding prior seasons where the pilot needs them. For tiles from the same acquisition, use deterministic overlap handling and record all source IDs. Compare collection versions and scale/offset behavior against reference products before committing to the catalog. [Earth Search collection notes](https://github.com/Element84/earth-search/blob/main/docs/collections/sentinel-2-l2a.md)
3. **Prepare and mask.** Read windows around the field, decode surface reflectance with the appropriate asset scale and offset, align the bands on versioned metric grids, and clip to the field. Use nearest-neighbor resampling for SCL and masks. Mask clouds, cirrus, shadows, snow, defective pixels and nodata. Keep the treatment of ambiguous classes and cloud-edge dilation configurable and versioned. Store valid area divided by total eligible field area, so an incomplete tile footprint cannot appear fully clear. [L2A band and mask reference](https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Data/S2L2A.html)
4. **Measure and render.** Compute NDVI as `(B08 − B04) / (B08 + B04)` on a 10 m grid. Compute NDMI as `(B8A − B11) / (B8A + B11)` at 20 m and record this specific band choice in the algorithm version. Handle invalid denominators explicitly. Store medians, percentiles, valid fraction and valid pixel counts. Generate true-color, masked index, and same-scale change layers with dates and legends. Compute pairwise change on the common valid pixels so changing cloud footprints cannot create a false decline. Keep the original observations available alongside the derived comparison.
5. **Publish with provenance.** Persist acquisition UTC, ingest time, collection and scene identifiers, source assets, boundary version, grid, resolution, algorithm and mask versions, and artifact references. Statuses should distinguish pending backfill, usable observation, insufficient coverage, stale imagery, and provider or processing failure. Show the last usable acquisition and last successful catalog check separately.

## Continuous monitoring and alerting

- Run a daily discovery check for followed fields. Recheck a rolling lookback to catch delayed scenes. Actual update cadence depends on acquisitions and usable coverage. Prioritize new acquisitions over backfills. Expose progress and allow pause/resume.
- Give each observation a unique key derived from field boundary version, acquisition group, collection, and processing version. Queue consumers must tolerate duplicate delivery. Publish the record only after artifacts are available. Retry transient errors with backoff, send repeated failures to a dead-letter queue, and replay after investigation. Recheck the active boundary and follow status before sending alerts.
- Begin with a robust baseline for the crop and season. Compare recent usable acquisitions and use a crop-stage-aligned historical baseline once enough comparable observations exist. During cold start, display trends and restrict anomaly alerts to cases the pilot rules can support. Check for recorded harvest, planting, irrigation, and rainfall around candidate events. Missing logs remain unknown.
- Use an initial comparison gate of at least 70% common valid area and sufficient interior pixels at that resolution. Calibrate this threshold and the minimum count against real parcels. Require a repeated change across two usable acquisitions for routine alerts. Calibrate the change magnitude, size of coherent patches, and alert cooldown with agronomists. Suppress duplicate alerts and record the rule version, observation IDs, trigger reason, and grower feedback.
- Make alerts actionable. Show the affected area, dates, magnitude, data coverage, and a suggested scouting check. A detected vegetation or canopy-moisture change can have multiple causes, including harvest, clouds, or water stress. Keep actual ET, weather, soil measurements, and irrigation logs as independently sourced evidence. Reuse the existing irrigation service only when its required inputs are available and validated.

## Interactive map and chat

The workspace combines a field selector, map layer controls, date comparison, trend chart, alert inbox, and conversation. Selecting a plotted observation opens its map. Choosing an alert opens the affected field and dates. Chat carries the selected farm, field, and date range into follow-up questions and asks for clarification when a field or period is ambiguous.

Proposed read tools are `get_field_summary`, `get_index_series`, `compare_observations`, `get_weather_context`, and `retrieve_agronomy_guidance`. Resolve identity and permissions on the server and bound date ranges and tool calls. The worker supplies all numerical measurements. The model can inspect approved RGB/index previews with dates, legends, and masks, then explain spatial patterns in the context of those measurements. If the visual description conflicts with structured evidence, show the measured evidence and omit the unsupported claim. Explicitly handle no usable imagery and insufficient history.

Return trusted evidence cards with field and observation IDs, acquisition dates, source, resolution, usable coverage, and chart or map references. Populate numeric values and evidence links server-side. Stream progress or narrative after tool execution and return verified structured evidence with the final response. Keep chats and media scoped to farm membership. Disallow free-form model execution, outbound asset URLs supplied by users, and model-driven farm or equipment changes.

### Proposed API and storage contracts

| Contract | Behavior |
| --- | --- |
| `POST /farms`, `POST /farms/{farm_id}/fields`, `PATCH /fields/{field_id}` | Register a farm, confirm a boundary, edit the boundary or follow state. Validate workspace membership. |
| `POST /fields/{field_id}/backfill`, `GET /jobs/{job_id}` | Request bounded asynchronous history and inspect progress. Deduplicate equivalent active requests. |
| `GET /fields/{field_id}/observations`, `GET /fields/{field_id}/timeseries`, `GET /fields/{field_id}/comparison` | Return paginated history, metric values, and date-specific comparisons with quality and authorized artifact links. |
| `POST /farms/{farm_id}/chat`, `GET /farms/{farm_id}/alerts` | Answer a field-scoped question and list alerts with source observations and scouting context. |
| Core records | Farm membership, field, field boundary version, observation, observation metrics, artifact, job, alert, and scouting feedback. Use database constraints for ownership links and uniqueness, and retain processing provenance for replay. |

Keep private boundaries, derived imagery, and scouting notes access-controlled. Use short-lived artifact access, encrypted storage, least-privilege worker roles, and a farm deletion workflow that removes derived artifacts and queued work. Record tenant-safe IDs and counts in logs. Avoid putting coordinates and private farm history in third-party URLs or logs. Measure per-field raster bytes, processing time, storage, and LLM use. Cap backfill ranges and worker concurrency during the pilot. Estimate production cost using measured cost per field-month across small and large parcels.

## Delivery sequence

Illustrative 12-week pilot for a small team with backend/geospatial engineering, frontend engineering, and part-time agronomy and operations support. Calendar estimates depend on data access and field participation.

| Phase | Work and owner | Exit evidence |
| --- | --- | --- |
| Week 1 · Feasibility | Geospatial lead and agronomist select the region and crops, collect consented boundaries and known field events, and sample imagery over one season. Review OpenFarm and EOSDA against the target workflow. Verify catalog access, sparse-pixel cases, cloud gaps, and S2 values against a reference. | Pilot fields accepted, coverage by field size summarized, labeled events and threshold hypotheses documented. |
| Weeks 2–4 · Satellite pipeline | Backend and geospatial engineers add field registration, storage, worker, backfill, quality gates, reproducible indices, previews, and observation APIs. | One real field runs end-to-end from polygon to dated images and repeatable series. Small and cloudy fields produce meaningful quality states. |
| Weeks 5–7 · Map and chat | Frontend and AI engineers build field onboarding, map/timeline, a before/after view, evidence cards, chat and image interpretation. Exercise the existing RAG and auth boundaries. | A user can ask a follow-up on a selected field and open the exact source observations. Existing API regressions pass. |
| Weeks 8–10 · Following and alerts | Backend and agronomy add scheduled refresh, alerts, feedback, job replay, and operational telemetry. Run alerts in shadow mode against historical and newly collected scouting notes. | Duplicate jobs have no duplicate downstream effects. Agronomists review candidate alerts and classify observed changes and false alarms. |
| Weeks 11–12 · Pilot release | Run usability sessions, review quality and cost, tune thresholds, and open the alert inbox to participating growers if release gates pass. | Growers can onboard and interpret evidence. Publish measured pilot results and a decision on extending coverage or improving the baseline. |

## Evaluation and release criteria

- **Geospatial correctness.** Use synthetic raster fixtures for band math, polygon clipping, cloud masks, offsets, reprojection, and tile seams. Cross-check real fields against a matched independent product over several acquisitions. Investigate differences in grids, masks and radiometric handling before setting a numeric tolerance. Include narrow fields, high cloud, and missing tiles.
- **Field usefulness.** Compare alerts with scouting notes and known management events. Label both alerts and a sample of non-alert periods to estimate missed changes. Split by farm and season wherever data permits. Initial release target is at least 80% of reviewed alerts judged useful for scouting, with reviewed counts, confidence intervals, recall where labels permit, and false alerts per field-month. Keep alerts in shadow mode if evidence is insufficient to judge performance.
- **Chat evidence.** Test date ambiguity, cross-farm denial, stale and cloudy images, image/metric disagreement, and requests for a definitive diagnosis. Require complete support for every numeric or date claim in the curated release set and zero cross-farm disclosure in access tests. Evaluate image-assisted answers against the text-and-metrics baseline on spatial questions.
- **Operations.** Proposed targets are 95% of new eligible observations published within 24 hours of catalog discovery while the system is healthy, and cached field views within two seconds at p95 on the pilot workload. Track discovery delay separately from processing latency. Test transient failures, duplicate deliveries, pause/resume, boundary changes and deletion.

## Research after the pilot

Evaluate Sentinel-1 for persistent optical gaps as its own radar signal, with terrain and acquisition geometry handled consistently. Evaluate higher-resolution imagery where parcel geometry limits Sentinel-2. Add region-appropriate ET once coverage and validation support the intended use. If supervised data becomes available, compare a Prithvi-based spatial model with simple index and temporal baselines on held-out farms and seasons. Advance a model when it improves a defined outcome such as scouting precision at an acceptable latency and cost.

The first engineering milestone is one confirmed field polygon, a verified Sentinel-2 time series, and a field-chat answer that links back to the exact evidence shown on the map.
