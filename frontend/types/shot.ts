export type ShotStatus = 'queued' | 'processing' | 'analyzed' | 'classified' | 'recommendation_ready' | 'failed';

export type TechnicalCategory = 'good_technique' | 'needs_improvement';

export interface EffectivenessData {
  shot_id: string;
  numeric_value: number;
  category: string;
  is_goal: boolean;
}

export interface ClassificationData {
  shot_id: string;
  predicted_label: TechnicalCategory;
  confidence: number;
  top_features: Record<string, number>;
  explanation: string;
}

export interface BiomechanicsData {
  impact_right_knee_angle?: number;
  impact_torso_angle?: number;
  impact_center_mass_y_norm?: number;
  impact_right_wrist_y_norm?: number;
  impact_shoulder_width_norm?: number;
  impact_right_foot_hip_distance_norm?: number;
  
  peak_vel_delta_right_leg_angle?: number;
  peak_vel_delta_torso_angle?: number;
  peak_vel_delta_right_knee_angle?: number;
  peak_vel_delta_center_mass_y_norm?: number;
  
  peak_accel_delta_right_leg_angle?: number;
  peak_accel_delta_torso_angle?: number;
  
  timing_peak_delta_right_leg_angle?: number;
  timing_peak_delta_torso_angle?: number;
  
  rom_torso_angle?: number;
  rom_right_knee_angle?: number;
  rom_right_leg_angle?: number;
  rom_center_mass_y_norm?: number;
  
  swing_right_knee_angle?: number;
  swing_center_mass_y_norm?: number;
  swing_torso_angle?: number;
  
  [key: string]: number | undefined;
}

export interface RecommendationData {
  summary: string;
  key_issue: string;
  feedback_text: string;
  drill_suggestion: string;
  confidence: number;
  is_mock?: boolean;
}

export interface RAGEvidence {
  faithfulness?: any;
  answer_relevance?: any;
  context_utilization?: any;
}

export interface EvaluationData {
  faithfulness: number;
  answer_relevance: number;
  context_utilization: number;
  overall_score: number;
  interpretation: string;
  evidence: RAGEvidence;
  warnings: string[];
}

export interface ShotDetail {
  id: string;
  video_id: string;
  impact_zone: string | null;
  ball_center_x: number | null;
  ball_center_y: number | null;
  timestamp: string;
  status: ShotStatus;
  effectiveness?: EffectivenessData;
  classification?: ClassificationData;
  biomechanics?: BiomechanicsData;
  recommendation?: RecommendationData;
  evaluation?: EvaluationData;
  is_goal_probability?: number;
  is_simulated?: boolean;
}
