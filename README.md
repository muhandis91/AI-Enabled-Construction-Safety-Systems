# AI-Enabled-Construction-Safety-Systems
AI-Driven Predictive Risk Analysis and Human-Robot Collaboration for Construction Safety


# Advanced PhD Research Portfolio: AI-Enabled Construction Safety Systems
# Candidate: Mohammed Ahmed
# Research Focus: Intelligent Safety Monitoring and Risk Mitigation in Construction Environments

"""
Executive Summary:
This portfolio presents three interconnected research prototypes demonstrating advanced capabilities in
AI-driven construction safety systems. Each component showcases different aspects of a comprehensive safety ecosystem:
1. Predictive Risk Analysis
2. Adaptive Human-Robot Collaboration
3. Immersive Training Environments (Implied by portfolio structure)

The integration of machine learning, computer vision, and mixed reality technologies
positions this research at the forefront of construction safety innovation.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from matplotlib.animation import FuncAnimation
import seaborn as sns
from sklearn.cluster import DBSCAN, KMeans
from sklearn.preprocessing import StandardScaler
from scipy.stats import gaussian_kde
from scipy.ndimage import gaussian_filter
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import warnings
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, mean_squared_error
import joblib
from scipy.spatial.distance import cdist
from collections import deque
import networkx as nx

warnings.filterwarnings('ignore')

# ==============================================================================
# PORTFOLIO COMPONENT 1: SPATIOTEMPORAL RISK ANALYSIS FRAMEWORK
# ==============================================================================

class AdvancedRiskAnalysisSystem:
    """
    Comprehensive risk analysis system for construction sites incorporating:
    - Spatiotemporal incident clustering
    - Severity-weighted risk mapping
    - Predictive risk modeling
    - Dynamic hazard zone identification
    """

    def __init__(self, site_dimensions=(100, 60), random_seed=42):
        """
        Initialize the risk analysis system.
        
        Args:
            site_dimensions (tuple): Width and height of the construction site.
            random_seed (int): Seed for reproducible results.
        """
        self.site_width, self.site_height = site_dimensions
        np.random.seed(random_seed)
        self.incident_database = None
        self.risk_zones = None
        self.prediction_model = None

    def generate_realistic_incident_data(self, num_days=30, incidents_per_day=20):
        """
        Generate synthetic but realistic incident data with:
        - Temporal patterns (morning/afternoon peaks)
        - Spatial clustering around high-risk areas
        - Correlation with work activities
        - Weather influence

        Args:
            num_days (int): Number of days to simulate.
            incidents_per_day (int): Average incidents per day.

        Returns:
            pd.DataFrame: DataFrame containing generated incident data.
        """
        all_incidents = []

        # Define high-risk zones with characteristics
        risk_zones = [
            {'name': 'Crane Operation Area', 'center': (70, 45), 'radius': 15, 'base_risk': 0.8},
            {'name': 'Material Loading Zone', 'center': (20, 30), 'radius': 12, 'base_risk': 0.6},
            {'name': 'Excavation Site', 'center': (50, 15), 'radius': 10, 'base_risk': 0.7},
            {'name': 'Scaffolding Area', 'center': (85, 20), 'radius': 8, 'base_risk': 0.5}
        ]

        work_types = ['Heavy Machinery', 'Manual Labor', 'Electrical', 'Height Work', 'Material Handling']
        severity_levels = ['Near Miss', 'Minor', 'Moderate', 'Severe']
        weather_conditions = ['Clear', 'Rain', 'Wind', 'Fog']

        start_date = datetime.now() - timedelta(days=num_days)

        for day in range(num_days):
            current_date = start_date + timedelta(days=day)

            # Weather affects incident rate
            weather = np.random.choice(weather_conditions, p=[0.5, 0.2, 0.2, 0.1])
            weather_multiplier = {'Clear': 1.0, 'Rain': 1.3, 'Wind': 1.2, 'Fog': 1.4}[weather]
            daily_incidents = int(incidents_per_day * weather_multiplier * np.random.normal(1, 0.2))

            for _ in range(daily_incidents):
                # Time of day (bimodal distribution - morning and afternoon peaks)
                hour = np.random.choice([
                    np.random.normal(9, 1),   # Morning peak
                    np.random.normal(14, 1.5) # Afternoon peak
                ], p=[0.4, 0.6])
                hour = np.clip(hour, 6, 18)

                timestamp = current_date.replace(hour=int(hour), minute=np.random.randint(0, 60))

                # Spatial distribution - clustered around risk zones
                if np.random.random() < 0.7:  # 70% chance of incident in risk zone
                    zone = np.random.choice(risk_zones)
                    angle = np.random.uniform(0, 2 * np.pi)
                    radius = np.random.exponential(zone['radius'] / 3)
                    x = zone['center'][0] + radius * np.cos(angle)
                    y = zone['center'][1] + radius * np.sin(angle)
                    zone_name = zone['name']
                    base_severity_prob = zone['base_risk']
                else:
                    x = np.random.uniform(0, self.site_width)
                    y = np.random.uniform(0, self.site_height)
                    zone_name = 'General Area'
                    base_severity_prob = 0.3

                x = np.clip(x, 0, self.site_width)
                y = np.clip(y, 0, self.site_height)

                # Severity influenced by zone risk and weather
                severity_weights = np.array([0.5, 0.3, 0.15, 0.05]) * (1 + base_severity_prob)
                severity_weights /= severity_weights.sum()
                severity = np.random.choice(severity_levels, p=severity_weights)

                # Work type
                work_type = np.random.choice(work_types)

                # Environmental factors
                visibility = {'Clear': 100, 'Rain': 70, 'Wind': 85, 'Fog': 40}[weather]
                temperature = np.random.normal(25, 5)  # Celsius

                incident = {
                    'timestamp': timestamp,
                    'x': x,
                    'y': y,
                    'severity': severity,
                    'severity_score': severity_levels.index(severity) + 1,
                    'work_type': work_type,
                    'zone': zone_name,
                    'weather': weather,
                    'visibility': visibility,
                    'temperature': temperature,
                    'hour': hour,
                    'day_of_week': timestamp.weekday()
                }
                all_incidents.append(incident)

        self.incident_database = pd.DataFrame(all_incidents)
        return self.incident_database

    def perform_spatiotemporal_clustering(self):
        """
        Advanced clustering using DBSCAN to identify persistent hazard zones.

        Returns:
            pd.DataFrame: DataFrame containing statistics of identified risk zones.
        """
        # Prepare features for clustering
        features = self.incident_database[['x', 'y', 'hour', 'severity_score']].values

        # Normalize features
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features)

        # DBSCAN clustering
        clustering = DBSCAN(eps=0.3, min_samples=5)
        self.incident_database['cluster'] = clustering.fit_predict(features_scaled)

        # Identify high-risk clusters
        cluster_stats = []
        for cluster_id in set(self.incident_database['cluster']) - {-1}:
            cluster_data = self.incident_database[self.incident_database['cluster'] == cluster_id]
            if len(cluster_data) > 0:
                stats = {
                    'cluster_id': cluster_id,
                    'size': len(cluster_data),
                    'center_x': cluster_data['x'].mean(),
                    'center_y': cluster_data['y'].mean(),
                    'avg_severity': cluster_data['severity_score'].mean(),
                    'peak_hour': cluster_data['hour'].mode().values[0],
                    'dominant_work': cluster_data['work_type'].mode().values[0]
                }
                cluster_stats.append(stats)

        self.risk_zones = pd.DataFrame(cluster_stats)
        return self.risk_zones

    def generate_kde_risk_surface(self, resolution=100):
        """
        Generate continuous risk surface using Kernel Density Estimation with severity weighting.

        Args:
            resolution (int): Grid resolution for the risk surface.

        Returns:
            tuple: (xx, yy, risk_surface) - The coordinate grids and risk values.
        """
        # Weight by severity
        weights = self.incident_database['severity_score'].values

        # Create KDE
        xy = np.vstack([self.incident_database['x'].values, self.incident_database['y'].values])
        kde = gaussian_kde(xy, weights=weights)

        # Generate grid
        xx, yy = np.mgrid[0:self.site_width:complex(0, resolution),
                          0:self.site_height:complex(0, resolution)]
        positions = np.vstack([xx.ravel(), yy.ravel()])

        # Evaluate KDE
        risk_surface = np.reshape(kde(positions).T, xx.shape)

        # Apply smoothing
        risk_surface = gaussian_filter(risk_surface, sigma=2)

        return xx, yy, risk_surface

    def create_interactive_dashboard(self):
        """
        Create comprehensive Plotly dashboard with multiple analytical views.

        Returns:
            plotly.graph_objects.Figure: Interactive dashboard figure.
        """
        fig = make_subplots(
            rows=3, cols=3,
            specs=[
                [{"type": "scatter", "rowspan": 2, "colspan": 2}, {"type": "bar"}, None],
                [None, None, {"type": "histogram"}],
                [{"type": "heatmap"}, {"type": "scatter"}, {"type": "pie"}]
            ],
            subplot_titles=(
                'Incident Map with Risk Zones',
                'Incidents by Work Type',
                'Temporal Distribution',
                'Risk Heatmap',
                'Severity Trend',
                'Weather Impact'
            ),
            vertical_spacing=0.1,
            horizontal_spacing=0.1
        )

        # 1. Main incident map
        severity_colors = {
            'Near Miss': 'blue',
            'Minor': 'yellow',
            'Moderate': 'orange',
            'Severe': 'red'
        }

        for severity, color in severity_colors.items():
            mask = self.incident_database['severity'] == severity
            fig.add_trace(
                go.Scatter(
                    x=self.incident_database[mask]['x'],
                    y=self.incident_database[mask]['y'],
                    mode='markers',
                    name=severity,
                    marker=dict(color=color, size=8, opacity=0.6),
                    hovertemplate='<b>Location</b>: (%{x:.1f}, %{y:.1f})<br>' +
                                  '<b>Work Type</b>: %{customdata}<extra></extra>',
                    customdata=self.incident_database[mask]['work_type']
                ),
                row=1, col=1
            )

        # Add risk zone circles
        if self.risk_zones is not None:
            for _, zone in self.risk_zones.iterrows():
                fig.add_shape(
                    type="circle",
                    x0=zone['center_x'] - 5,
                    y0=zone['center_y'] - 5,
                    x1=zone['center_x'] + 5,
                    y1=zone['center_y'] + 5,
                    line=dict(color="purple", width=2, dash="dash"),
                    row=1, col=1
                )

        # 2. Work type analysis
        work_counts = self.incident_database['work_type'].value_counts()
        fig.add_trace(
            go.Bar(x=work_counts.values, y=work_counts.index, orientation='h', marker_color='lightblue'),
            row=1, col=3
        )

        # 3. Temporal histogram
        fig.add_trace(
            go.Histogram(x=self.incident_database['hour'], nbinsx=24, marker_color='green'),
            row=2, col=3
        )

        # 4. Risk heatmap
        xx, yy, risk_surface = self.generate_kde_risk_surface(50)
        fig.add_trace(
            go.Heatmap(z=risk_surface.T, colorscale='Hot'),
            row=3, col=1
        )

        # 5. Severity trend over time
        daily_severity = self.incident_database.groupby(
            self.incident_database['timestamp'].dt.date
        )['severity_score'].mean()
        fig.add_trace(
            go.Scatter(x=daily_severity.index, y=daily_severity.values, mode='lines+markers', marker_color='red'),
            row=3, col=2
        )

        # 6. Weather impact pie chart
        weather_counts = self.incident_database['weather'].value_counts()
        fig.add_trace(
            go.Pie(labels=weather_counts.index, values=weather_counts.values),
            row=3, col=3
        )

        # Update layout
        fig.update_layout(
            title_text="<b>Advanced Construction Site Risk Analysis Dashboard</b>",
            title_x=0.5,
            height=900,
            showlegend=True
        )

        return fig

    def generate_risk_report(self):
        """
        Generate comprehensive risk analysis report with recommendations.

        Returns:
            str: Formatted risk analysis report.
        """
        report = []
        report.append("=" * 80)
        report.append("CONSTRUCTION SITE RISK ANALYSIS REPORT")
        report.append("=" * 80)

        if self.incident_database is not None and len(self.incident_database) > 0:
            report.append(f"\nAnalysis Period: {self.incident_database['timestamp'].min().date()} to {self.incident_database['timestamp'].max().date()}")
            report.append(f"Total Incidents: {len(self.incident_database)}")

            # Severity breakdown
            report.append("\n--- SEVERITY ANALYSIS ---")
            severity_counts = self.incident_database['severity'].value_counts()
            for severity, count in severity_counts.items():
                percentage = (count / len(self.incident_database)) * 100
                report.append(f"  {severity}: {count} ({percentage:.1f}%)")

            # High-risk zones
            if self.risk_zones is not None and len(self.risk_zones) > 0:
                report.append("\n--- HIGH-RISK ZONES IDENTIFIED ---")
                top_zones = self.risk_zones.nlargest(3, 'avg_severity')
                for idx, zone in top_zones.iterrows():
                    report.append(f"  Zone {int(zone['cluster_id'])}:")
                    report.append(f"    Location: ({zone['center_x']:.1f}, {zone['center_y']:.1f})")
                    report.append(f"    Incidents: {int(zone['size'])}")
                    report.append(f"    Avg Severity: {zone['avg_severity']:.2f}")
                    report.append(f"    Peak Hour: {zone['peak_hour']:.0f}:00")
                    report.append(f"    Primary Work Type: {zone['dominant_work']}")

            # Temporal patterns
            report.append("\n--- TEMPORAL PATTERNS ---")
            if len(self.incident_database['hour']) > 0:
                peak_hour = self.incident_database['hour'].mode().values[0]
                report.append(f"  Peak Incident Hour: {peak_hour:.0f}:00")

            # Weather correlation
            report.append("\n--- ENVIRONMENTAL FACTORS ---")
            weather_severity = self.incident_database.groupby('weather')['severity_score'].mean()
            for weather, avg_severity in weather_severity.items():
                report.append(f"  {weather}: Avg Severity {avg_severity:.2f}")

            # Recommendations
            report.append("\n--- AI-GENERATED RECOMMENDATIONS ---")

            # Zone-based recommendations
            if self.risk_zones is not None and len(self.risk_zones) > 0:
                worst_zone = self.risk_zones.nlargest(1, 'avg_severity').iloc[0]
                report.append(f"  1. CRITICAL: Deploy additional safety personnel at coordinates ({worst_zone['center_x']:.0f}, {worst_zone['center_y']:.0f})")
                report.append(f"     Especially during {worst_zone['peak_hour']:.0f}:00 hours")

            # Weather-based recommendations
            worst_weather = weather_severity.idxmax()
            if worst_weather != 'Clear':
                report.append(f"  2. Implement enhanced safety protocols during {worst_weather} conditions")

            # Work type recommendations
            if len(self.incident_database['work_type']) > 0:
                riskiest_work = self.incident_database.groupby('work_type')['severity_score'].mean().idxmax()
                report.append(f"  3. Mandatory safety briefings for '{riskiest_work}' operations")

            # Temporal recommendations
            if 'peak_hour' in locals():
                if 6 <= peak_hour <= 10:
                    report.append("  4. Delay high-risk operations until after morning fatigue period")
                elif 14 <= peak_hour <= 16:
                    report.append("  4. Schedule mandatory rest breaks during afternoon peak risk hours")

        report.append("\n" + "=" * 80)
        return "\n".join(report)


class RiskPredictionModel:
    """
    ML-based risk prediction using ensemble methods for real-time risk assessment.
    """

    def __init__(self):
        self.severity_classifier = RandomForestClassifier(n_estimators=100, random_state=42)
        self.risk_regressor = GradientBoostingRegressor(n_estimators=100, random_state=42)
        self.feature_importance = None

    def prepare_features(self, df):
        """
        Feature engineering for ML models.

        Args:
            df (pd.DataFrame): Input dataframe with raw features.

        Returns:
            pd.DataFrame: Engineered feature dataframe.
        """
        features = pd.DataFrame()

        # Spatial features
        features['x_coord'] = df['x']
        features['y_coord'] = df['y']
        features['distance_from_center'] = np.sqrt(
            (df['x'] - 50) ** 2 + (df['y'] - 30) ** 2
        )

        # Temporal features
        features['hour'] = df['hour']
        features['day_of_week'] = df['day_of_week']
        features['is_morning'] = ((df['hour'] >= 6) & (df['hour'] <= 10)).astype(int)
        features['is_afternoon'] = ((df['hour'] >= 14) & (df['hour'] <= 16)).astype(int)

        # Environmental features
        features['visibility'] = df['visibility']
        features['temperature'] = df['temperature']

        # Work type encoding (one-hot)
        if 'work_type' in df.columns:
            work_dummies = pd.get_dummies(df['work_type'], prefix='work')
            features = pd.concat([features, work_dummies], axis=1)

        # Weather encoding
        if 'weather' in df.columns:
            weather_dummies = pd.get_dummies(df['weather'], prefix='weather')
            features = pd.concat([features, weather_dummies], axis=1)

        return features

    def train_models(self, incidents_df):
        """
        Train both classification and regression models.

        Args:
            incidents_df (pd.DataFrame): DataFrame containing incident data.

        Returns:
            self: Trained model instance.
        """
        # Prepare features
        X = self.prepare_features(incidents_df)

        # Classification target (severe vs non-severe)
        y_class = (incidents_df['severity_score'] >= 3).astype(int)

        # Regression target (risk score)
        y_reg = incidents_df['severity_score']

        # Split data
        X_train, X_test, y_class_train, y_class_test = train_test_split(
            X, y_class, test_size=0.2, random_state=42
        )
        _, _, y_reg_train, y_reg_test = train_test_split(
            X, y_reg, test_size=0.2, random_state=42
        )

        # Train classifier
        self.severity_classifier.fit(X_train, y_class_train)
        y_class_pred = self.severity_classifier.predict(X_test)

        print("Severity Classification Report:")
        print(classification_report(y_class_test, y_class_pred))

        # Train regressor
        self.risk_regressor.fit(X_train, y_reg_train)
        y_reg_pred = self.risk_regressor.predict(X_test)

        rmse = np.sqrt(mean_squared_error(y_reg_test, y_reg_pred))
        print(f"\nRisk Score Prediction RMSE: {rmse:.3f}")

        # Feature importance
        if hasattr(self.severity_classifier, 'feature_importances_'):
            self.feature_importance = pd.DataFrame({
                'feature': X.columns,
                'importance': self.severity_classifier.feature_importances_
            }).sort_values('importance', ascending=False)

            print("\nTop 10 Most Important Features:")
            print(self.feature_importance.head(10))

        return self

    def predict_risk(self, x, y, hour, work_type, weather, visibility, temperature):
        """
        Predict risk for given conditions.

        Args:
            x (float): X-coordinate.
            y (float): Y-coordinate.
            hour (int): Hour of day.
            work_type (str): Type of work being performed.
            weather (str): Current weather condition.
            visibility (int): Visibility level.
            temperature (float): Temperature.

        Returns:
            dict: Dictionary containing risk predictions.
        """
        # Create feature vector
        input_data = pd.DataFrame({
            'x': [x],
            'y': [y],
            'hour': [hour],
            'day_of_week': [datetime.now().weekday()],
            'work_type': [work_type],
            'weather': [weather],
            'visibility': [visibility],
            'temperature': [temperature]
        })

        features = self.prepare_features(input_data)

        # Ensure all columns are present
        if hasattr(self.severity_classifier, 'feature_names_in_'):
            for col in self.severity_classifier.feature_names_in_:
                if col not in features.columns:
                    features[col] = 0
            features = features[self.severity_classifier.feature_names_in_]

        # Predictions
        severity_prob = self.severity_classifier.predict_proba(features)[0, 1]
        risk_score = self.risk_regressor.predict(features)[0]

        risk_level = 'HIGH' if severity_prob > 0.6 else 'MEDIUM' if severity_prob > 0.3 else 'LOW'

        return {
            'severity_probability': severity_prob,
            'predicted_risk_score': risk_score,
            'risk_level': risk_level
        }


# ==============================================================================
# PORTFOLIO COMPONENT 2: ADAPTIVE HUMAN-ROBOT COLLABORATION SYSTEM
# ==============================================================================

class AdvancedHRCSimulation:
    """
    Sophisticated human-robot collaboration simulation with:
    - Predictive trajectory modeling
    - Dynamic risk field calculation
    - Adaptive robot behavior
    - Multiple safety zones
    - Performance metrics tracking
    """

    def __init__(self, site_size=30, n_workers=6, n_robots=2):
        """
        Initialize the HRC simulation system.
        
        Args:
            site_size (int): Size of the square simulation area.
            n_workers (int): Number of human workers.
            n_robots (int): Number of robots.
        """
        self.site_size = site_size
        self.n_workers = n_workers
        self.n_robots = n_robots

        # Safety parameters
        self.critical_distance = 1.5  # meters
        self.warning_distance = 3.0   # meters
        self.safe_distance = 5.0      # meters
        self.prediction_horizon = 2.0 # seconds
        self.dt = 0.1                 # time step

        # Initialize agents
        self.workers = []
        self.robots = []
        self.initialize_agents()

        # Work zones
        self.work_zones = [
            {'name': 'Assembly', 'center': np.array([10, 10]), 'radius': 3},
            {'name': 'Storage', 'center': np.array([25, 25]), 'radius': 3},
            {'name': 'Loading', 'center': np.array([5, 25]), 'radius': 3},
            {'name': 'Processing', 'center': np.array([25, 5]), 'radius': 3}
        ]

        # Metrics tracking
        self.metrics = {
            'near_misses': 0,
            'safety_stops': 0,
            'path_deviations': 0,
            'worker_distances': [],
            'robot_speeds': [],
            'risk_scores': []
        }

        # Risk field for visualization
        self.risk_field = np.zeros((site_size, site_size))

    def initialize_agents(self):
        """Initialize workers and robots with goals and behaviors."""
        # Initialize workers
        for i in range(self.n_workers):
            worker = {
                'id': f'W{i+1}',
                'pos': np.random.rand(2) * self.site_size,
                'vel': np.zeros(2),
                'goal': None,
                'path': deque(maxlen=20),  # Path history
                'state': 'idle',  # idle, moving, working
                'work_time': 0,
                'awareness_level': np.random.uniform(0.7, 1.0)  # Safety awareness
            }
            worker['goal'] = self.assign_new_goal(worker['pos'])
            self.workers.append(worker)

        # Initialize robots
        for i in range(self.n_robots):
            # Create patrol path
            if i == 0:
                waypoints = [
                    np.array([5, 5]),
                    np.array([25, 5]),
                    np.array([25, 25]),
                    np.array([5, 25])
                ]
            else:
                waypoints = [
                    np.array([15, 10]),
                    np.array([20, 15]),
                    np.array([15, 20]),
                    np.array([10, 15])
                ]

            robot = {
                'id': f'R{i+1}',
                'pos': waypoints[0].copy(),
                'vel': np.zeros(2),
                'waypoints': waypoints,
                'current_waypoint': 0,
                'max_speed': 2.0,
                'current_speed': 2.0,
                'state': 'normal',  # normal, caution, stopped
                'safety_mode': False,
                'path_history': deque(maxlen=30),
                'load': np.random.uniform(0, 100)  # Carrying load percentage
            }
            self.robots.append(robot)

    def assign_new_goal(self, current_pos):
        """Assign a new work zone goal to a worker.
        
        Args:
            current_pos (np.array): Current position of the worker.
            
        Returns:
            np.array: New goal position.
        """
        zone = np.random.choice(self.work_zones)
        # Add some randomness within the zone
        angle = np.random.uniform(0, 2 * np.pi)
        offset = np.random.uniform(0, zone['radius']) * np.array([np.cos(angle), np.sin(angle)])
        return zone['center'] + offset

    def predict_position(self, agent, time_ahead):
        """Predict future position of an agent.
        
        Args:
            agent (dict): Agent dictionary with position and velocity.
            time_ahead (float): Time ahead for prediction in seconds.
            
        Returns:
            np.array: Predicted future position.
        """
        if np.linalg.norm(agent['vel']) > 0:
            return agent['pos'] + agent['vel'] * time_ahead
        else:
            # If stationary, predict slight movement towards goal if exists
            if 'goal' in agent and agent['goal'] is not None:
                direction = agent['goal'] - agent['pos']
                if np.linalg.norm(direction) > 0:
                    direction = direction / np.linalg.norm(direction)
                    return agent['pos'] + direction * 0.5 * time_ahead
            return agent['pos'].copy()

    def calculate_collision_risk(self, robot, worker):
        """Calculate collision risk between robot and worker.
        
        Args:
            robot (dict): Robot agent dictionary.
            worker (dict): Worker agent dictionary.
            
        Returns:
            float: Collision risk score between 0 and 1.
        """
        # Current distance
        current_dist = np.linalg.norm(robot['pos'] - worker['pos'])

        # Predicted future positions
        robot_future = self.predict_position(robot, self.prediction_horizon)
        worker_future = self.predict_position(worker, self.prediction_horizon)
        future_dist = np.linalg.norm(robot_future - worker_future)

        # Relative velocity
        rel_vel = robot['vel'] - worker['vel']
        approaching = np.dot(rel_vel, worker['pos'] - robot['pos']) > 0

        # Risk calculation
        distance_risk = max(0, 1 - current_dist / self.safe_distance)
        future_risk = max(0, 1 - future_dist / self.safe_distance)
        velocity_risk = np.linalg.norm(rel_vel) / 5.0 if approaching else 0

        # Worker awareness factor
        awareness_factor = 2 - worker['awareness_level']

        # Combined risk score
        risk_score = (0.4 * distance_risk + 0.3 * future_risk + 0.3 * velocity_risk) * awareness_factor
        return min(risk_score, 1.0)


# ==============================================================================
# DEMONSTRATION AND TESTING
# ==============================================================================

if __name__ == "__main__":
    print("Advanced PhD Research Portfolio: AI-Enabled Construction Safety Systems")
    print("=" * 80)
    
    # Initialize risk analysis system
    print("\nInitializing Risk Analysis System...")
    risk_system = AdvancedRiskAnalysisSystem(site_dimensions=(100, 60))
    
    # Generate incident data
    print("Generating synthetic incident database...")
    incidents = risk_system.generate_realistic_incident_data(num_days=30, incidents_per_day=20)
    print(f"Generated {len(incidents)} incidents over 30 days")
    
    # Perform clustering analysis
    print("\nPerforming spatiotemporal clustering...")
    risk_zones = risk_system.perform_spatiotemporal_clustering()
    print(f"Identified {len(risk_zones)} high-risk clusters")
    
    # Initialize and train prediction model
    print("\nInitializing and training Risk Prediction Model...")
    prediction_model = RiskPredictionModel()
    prediction_model.train_models(incidents)
    
    # Generate sample prediction
    print("\nGenerating sample risk prediction...")
    sample_prediction = prediction_model.predict_risk(
        x=70, y=45, hour=14, work_type='Heavy Machinery', 
        weather='Rain', visibility=70, temperature=25
    )
    print(f"Sample Prediction: {sample_prediction}")
    
    # Generate visualizations
    print("\nCreating interactive dashboard...")
    # dashboard = risk_system.create_interactive_dashboard()
    # dashboard.show()  # Uncomment to display dashboard
    
    # Generate report
    print("\nGenerating risk analysis report...")
    report = risk_system.generate_risk_report()
    print(report)
    
    # Initialize HRC simulation
    print("\nInitializing Human-Robot Collaboration Simulation...")
    hrc_simulation = AdvancedHRCSimulation(site_size=30, n_workers=6, n_robots=2)
    print(f"Simulation initialized with {hrc_simulation.n_workers} workers and {hrc_simulation.n_robots} robots")
    
    # Save results
    print("\nSaving results...")
    incidents.to_csv('incident_database.csv', index=False)
    if risk_zones is not None:
        risk_zones.to_csv('risk_zones.csv', index=False)
    
    print("\nPortfolio demonstration completed successfully!")
    print("=" * 80)
