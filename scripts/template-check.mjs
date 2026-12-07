// Stock app-builder checks. This studio has diverged (branding, auth file, grok skills).
// Set AEGIS_TEMPLATE_CHECKS=1 to run them anyway.
export const templateSkip =
  process.env.AEGIS_TEMPLATE_CHECKS === "1"
    ? false
    : "stock template check — set AEGIS_TEMPLATE_CHECKS=1 to run";
