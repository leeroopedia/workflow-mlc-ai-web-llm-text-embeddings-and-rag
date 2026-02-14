/**
 * Input formatting utilities for embedding models.
 *
 * Different embedding models expect different input formats. Snowflake Arctic
 * Embed models require [CLS] and [SEP] token wrapping, and queries need a
 * task-specific prefix for asymmetric retrieval.
 */

import { SNOWFLAKE_QUERY_PREFIX } from "../../config/models";

/**
 * Format a document for embedding with the Snowflake Arctic Embed model.
 * Documents are wrapped with [CLS] and [SEP] tokens.
 *
 * @param text - The raw document text.
 * @returns Formatted document string.
 */
export function formatDocument(text: string): string {
  return `[CLS] ${text} [SEP]`;
}

/**
 * Format a query for embedding with the Snowflake Arctic Embed model.
 * Queries are wrapped with [CLS] and [SEP] tokens and include the
 * retrieval-optimized prefix.
 *
 * @param text - The raw query text.
 * @param prefix - Query prefix for asymmetric retrieval. Defaults to
 *                 the Snowflake-recommended prefix.
 * @returns Formatted query string.
 */
export function formatQuery(
  text: string,
  prefix: string = SNOWFLAKE_QUERY_PREFIX,
): string {
  return `[CLS] ${prefix}${text} [SEP]`;
}

/**
 * Format multiple documents for batch embedding.
 *
 * @param texts - Array of raw document texts.
 * @returns Array of formatted document strings.
 */
export function formatDocuments(texts: string[]): string[] {
  return texts.map(formatDocument);
}

/**
 * Format multiple queries for batch embedding.
 *
 * @param texts - Array of raw query texts.
 * @param prefix - Query prefix for asymmetric retrieval.
 * @returns Array of formatted query strings.
 */
export function formatQueries(
  texts: string[],
  prefix: string = SNOWFLAKE_QUERY_PREFIX,
): string[] {
  return texts.map((text) => formatQuery(text, prefix));
}
