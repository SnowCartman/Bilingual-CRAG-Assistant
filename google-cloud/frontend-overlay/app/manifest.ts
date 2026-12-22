import type { MetadataRoute } from "next";

export default function manifest(): MetadataRoute.Manifest {
  return {
    name: "DE-RU Assistant",
    short_name: "DE-RU",
    start_url: "/",
    display: "standalone",
    background_color: "#FAF9F5",
    theme_color: "#FAF9F5",
    icons: [{ src: "/apple-icon", sizes: "180x180", type: "image/png" }],
  };
}
