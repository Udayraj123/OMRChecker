/** `string` that keeps a union's literal members visible to readers and editors. */
export type OpenString = string & Record<never, never>;
