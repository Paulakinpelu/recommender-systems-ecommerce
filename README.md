# Recommender Systems for E-commerce

Interactive demo by **Paul Akinpelu**: rate products and get explainable recommendations from a hybrid of

- **Content-based filtering** — TF-IDF vectors over category, brand and tags; rating-weighted taste profile; cosine similarity.
- **User-based collaborative filtering** — cosine similarity to sample shoppers; similarity-weighted predicted ratings.
- **Hybrid blend** — adjustable α weight, with per-item explanations (shared tags, match strength, neighbours).

Static HTML/JS, no server, no data leaves the browser. Sample catalogue (24 products) and shoppers are synthetic.

## Run locally
Open `index.html`, or serve the folder: `python3 -m http.server`

## Tests
`node test.js` — cosine hand-checks, content/collaborative ranking, cold start, α extremes.

## Support
Sponsor: https://github.com/sponsors/Paulakinpelu · Homepage: https://paulakinpelu.github.io/
Scholar: https://scholar.google.com/citations?user=SHcDA0QAAAAJ&hl=en · ORCID: https://orcid.org/0009-0007-4489-5642

#OpenSource #GitHubSponsors #MachineLearning #DataScience #RecommenderSystems #Ecommerce

## ♥ Support

[![♥ Support](https://img.shields.io/badge/%E2%99%A5_Support-Paulakinpelu-ea4aaa?style=for-the-badge&logo=githubsponsors&logoColor=white)](https://github.com/sponsors/Paulakinpelu)

If this project helps you, please consider sponsoring @Paulakinpelu on GitHub Sponsors.
