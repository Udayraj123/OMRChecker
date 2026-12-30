/** `samples/factory/catalog.json` shape. */

export interface CatalogSample {
  id: string;
  label: string;
  file?: string;
  relative?: string;
}

export interface FactoryCatalog {
  default?: string;
  samples?: CatalogSample[];
  bay_activity_host?: string;
}
