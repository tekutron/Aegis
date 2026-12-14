// Stock app-builder checks. This studio has diverged (branding, auth file, grok skills).
// Set XAE_TEMPLATE_CHECKS=1 to run them anyway.
export const templateSkip =
  process.env.XAE_TEMPLATE_CHECKS === "1"
    ? false
    : "stock template check — set XAE_TEMPLATE_CHECKS=1 to run";
