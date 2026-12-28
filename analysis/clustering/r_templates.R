source("visualization/r_helpers.R")
df <- read_dataset("clusters")
out <- scenario_dir("clustering")
X <- scale(df[c("x", "z", "w", "v")])
set.seed(42)
km <- kmeans(X, centers = 3, nstart = 20)
hc <- hclust(dist(X), method = "ward.D2")
hierarchical <- cutree(hc, k = 3)
pca <- prcomp(X, center = FALSE, scale. = FALSE)
scores <- as.data.frame(pca$x[, 1:2])
long <- rbind(
  transform(scores, cluster = factor(km$cluster), algorithm = "K-means"),
  transform(scores, cluster = factor(hierarchical), algorithm = "Hierarchical")
)
p <- ggplot(long, aes(PC1, PC2, color = cluster)) +
  geom_point(alpha = 0.8) + facet_wrap(~algorithm) +
  labs(title = "Standardized four-feature clustering projected to PCA") + theme_minimal()
save_plot(p, file.path(out, "ggplot2_pca_clusters.png"))
png(file.path(out, "base_r_dendrogram.png"), width = 1200, height = 800, res = 120)
plot(hc, labels = FALSE, main = "Hierarchical clustering", xlab = "Observations", sub = "")
rect.hclust(hc, k = 3, border = "steelblue")
dev.off()
write.csv(data.frame(scores, kmeans = km$cluster, hierarchical = hierarchical),
          file.path(out, "cluster_assignments.csv"), row.names = FALSE)
