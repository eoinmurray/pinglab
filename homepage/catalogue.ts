export interface Report {
  id: string;
  title: string;
  description: string;
  format: 'article' | 'slides';
  date: string | null;
  slides: number;
  demolab_version: string;
  /** Compatibility alias for v1 catalogue consumers. */
  system_version: string;
}

export interface Catalogue {
  schema: 'pinglab.publication/v1';
  created_at: string;
  profile?: {
    name?: string;
    affiliation?: string;
    links?: { label: string; url: string }[];
  };
  title: string;
  description: string;
  demolab_version: string;
  /** Compatibility alias for v1 catalogue consumers. */
  system_version: string;
  base_path: string;
  custom_domain: string | null;
  preview_port: number;
  redirects: Record<string, string>;
  reports: Report[];
}

