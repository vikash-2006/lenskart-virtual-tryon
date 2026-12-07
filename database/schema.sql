CREATE DATABASE IF NOT EXISTS lenskart_tryon;
USE lenskart_tryon;

-- Eyewear frames catalog
CREATE TABLE IF NOT EXISTS frames (
    id INT AUTO_INCREMENT PRIMARY KEY,
    name VARCHAR(100) NOT NULL,
    style VARCHAR(50) NOT NULL,           -- e.g., Wayfarer, Aviator, Round, Cat-Eye, Rectangle
    recommended_shapes VARCHAR(255) NOT NULL, -- e.g., "Round,Oval"
    size_category ENUM('Narrow', 'Medium', 'Wide') NOT NULL,
    image_path VARCHAR(255) NOT NULL,     -- e.g., "/static/frames/wayfarer.png"
    price_inr INT NOT NULL DEFAULT 1500,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Log user face-shape analyses & recommendations
CREATE TABLE IF NOT EXISTS tryon_logs (
    id INT AUTO_INCREMENT PRIMARY KEY,
    detected_face_shape VARCHAR(50) NOT NULL,
    confidence FLOAT NOT NULL,
    recommended_size ENUM('Narrow', 'Medium', 'Wide') NOT NULL,
    pd_ratio FLOAT NOT NULL,
    selected_frame_id INT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (selected_frame_id) REFERENCES frames(id) ON DELETE SET NULL
);

-- ML Telemetry & Drift Monitoring
CREATE TABLE IF NOT EXISTS telemetry_logs (
    id INT AUTO_INCREMENT PRIMARY KEY,
    yolo_ms FLOAT NOT NULL,
    mediapipe_ms FLOAT NOT NULL,
    classifier_ms FLOAT NOT NULL,
    total_ms FLOAT NOT NULL,
    confidence FLOAT NOT NULL,
    low_confidence_drift BOOLEAN NOT NULL DEFAULT FALSE,
    rf_shape VARCHAR(50) NULL,
    cnn_shape VARCHAR(50) NULL,
    ab_agreement BOOLEAN NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Seed sample frames
INSERT INTO frames (name, style, recommended_shapes, size_category, image_path, price_inr) VALUES
('Classic Black Wayfarer', 'Wayfarer', 'Round,Oval,Heart', 'Medium', '/static/frames/wayfarer.png', 1999),
('Gold Rim Aviator', 'Aviator', 'Square,Oval,Diamond', 'Wide', '/static/frames/aviator.png', 2499),
('Vintage Round Tortoise', 'Round', 'Square,Heart,Diamond', 'Narrow', '/static/frames/round.png', 1799),
('Sleek Matte Rectangle', 'Rectangle', 'Round,Oval', 'Medium', '/static/frames/rectangle.png', 1599),
('Chic Cat-Eye', 'Cat-Eye', 'Diamond,Square,Oval', 'Narrow', '/static/frames/cateye.png', 2199),
('Navy Blue Wayfarer', 'Wayfarer', 'Round,Oval,Heart', 'Wide', '/static/frames/wayfarer_navy.png', 2099),
('Tortoise Shell Wayfarer', 'Wayfarer', 'Round,Oval,Square', 'Medium', '/static/frames/wayfarer_tortoise.png', 2299),
('Crystal Clear Wayfarer', 'Wayfarer', 'Round,Oval,Heart', 'Narrow', '/static/frames/wayfarer_crystal.png', 1899),
('Silver Rim Aviator', 'Aviator', 'Square,Oval,Diamond', 'Wide', '/static/frames/aviator_silver.png', 2599),
('Rose Gold Aviator', 'Aviator', 'Heart,Oval,Diamond', 'Medium', '/static/frames/aviator_rosegold.png', 2699),
('Gunmetal Aviator', 'Aviator', 'Square,Oval', 'Wide', '/static/frames/aviator_gunmetal.png', 2399),
('Minimalist Gold Round', 'Round', 'Square,Heart,Diamond', 'Medium', '/static/frames/round_gold.png', 1999),
('Matte Black Round', 'Round', 'Square,Diamond,Oval', 'Medium', '/static/frames/round_black.png', 1799),
('Emerald Green Round', 'Round', 'Square,Heart,Oval', 'Narrow', '/static/frames/round_emerald.png', 1899),
('Gunmetal Rectangle', 'Rectangle', 'Round,Oval,Heart', 'Wide', '/static/frames/rectangle_gunmetal.png', 1699),
('Burgundy Rectangle', 'Rectangle', 'Round,Oval', 'Medium', '/static/frames/rectangle_burgundy.png', 1799),
('Cobalt Blue Rectangle', 'Rectangle', 'Round,Oval,Heart', 'Narrow', '/static/frames/rectangle_blue.png', 1699),
('Jet Black Cat-Eye', 'Cat-Eye', 'Diamond,Square,Heart', 'Medium', '/static/frames/cateye_black.png', 2299),
('Gold Wire Cat-Eye', 'Cat-Eye', 'Diamond,Oval,Heart', 'Narrow', '/static/frames/cateye_gold.png', 2499),
('Classic Black Clubmaster', 'Clubmaster', 'Round,Oval,Heart,Diamond', 'Medium', '/static/frames/clubmaster_black.png', 2399),
('Lenskart Air Studio Pro 1', 'Wayfarer', 'Round,Oval,Heart,Square', 'Medium', '/static/frames/real_frame_1.png', 2499),
('Lenskart Hustlr Classic 2', 'Rectangle', 'Round,Oval,Heart', 'Wide', '/static/frames/real_frame_2.png', 2799),
('Vincent Chase Sleek 3', 'Aviator', 'Square,Oval,Heart,Diamond', 'Wide', '/static/frames/real_frame_3.png', 2199),
('John Jacobs Executive 4', 'Round', 'Square,Heart,Oval', 'Medium', '/static/frames/real_frame_4.png', 3499),
('Lenskart Blu Zero 5', 'Wayfarer', 'Round,Oval,Square', 'Narrow', '/static/frames/real_frame_5.png', 1999),
('Vincent Chase Urban 6', 'Rectangle', 'Round,Oval,Heart', 'Medium', '/static/frames/real_frame_6.png', 2299),
('John Jacobs Minimal 7', 'Round', 'Square,Oval,Diamond', 'Narrow', '/static/frames/real_frame_7.png', 3299),
('Lenskart Air Flex 8', 'Cat-Eye', 'Heart,Oval,Diamond', 'Medium', '/static/frames/real_frame_8.png', 2599),
('Vincent Chase Browline 9', 'Clubmaster', 'Round,Oval,Heart,Square', 'Wide', '/static/frames/real_frame_9.png', 2699),
('Lenskart Bold Brow 10', 'Clubmaster', 'Round,Oval,Heart,Square', 'Medium', '/static/frames/real_frame_10.png', 2899);
