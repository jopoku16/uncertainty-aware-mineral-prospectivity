# Public data sources

Source data are public but are not copied into this repository. Download the original records directly and retain the source metadata.

- USGS Mineral Resources Data System (MRDS): https://mrdata.usgs.gov/mrds/
- USGS State Geologic Map Compilation (SGMC): https://mrdata.usgs.gov/geology/state/
- USGS magnetic anomaly data: https://mrdata.usgs.gov/magnetic/
- USGS gravity data: https://mrdata.usgs.gov/gravity/
- USGS USMIN Nevada mine and prospect feature inventory: https://mrdata.usgs.gov/usmin/
- British Columbia Geological Survey MINFILE point layer: https://delivery.maps.gov.bc.ca/arcgis/rest/services/whse/bcgw_pub_whse_mineral_tenure/MapServer/61
- Natural Earth 10m admin-1 states and provinces (public domain), used for the coverage mask: https://www.naturalearthdata.com/ . Place ne_10m_admin_1_states_provinces.zip in data/raw/boundaries_naturalearth/.

The experiments use derived grid-level features. Exact versions, download dates, geographic extents, and processing choices must be recorded with every reproduction run. USMIN is used only in the separate external corroboration audit; it is not an NGETF training feature. In the BC MINFILE audit, Au-labelled records define evaluation labels and are excluded from all predictor context; buffered audits also exclude nearby non-gold context. The blind porphyry-Au transfer uses MINFILE's formal L02, L03, and L04 deposit-type codes as target labels and uses no BC target label in model fitting or context construction.
