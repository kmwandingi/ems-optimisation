"""
Admin panel for viewing EMS Scheduler database statistics and participant data.
Access via: http://your-app-url/?admin=1
"""

import streamlit as st
import pandas as pd
from database import get_participant_stats, get_participant_data, export_all_data
import json
from datetime import datetime

def render_admin_panel():
    """Render the admin statistics panel."""
    st.markdown("## 📊 EMS Scheduler Admin Panel")
    
    # Get overall statistics
    stats = get_participant_stats()
    
    if not stats:
        st.error("Unable to load database statistics")
        return
    
    # Overview metrics
    st.markdown("### Overview")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Participants", stats.get("total_participants", 0))
    
    with col2:
        st.metric("Active Sessions", stats.get("active_sessions", 0))
    
    with col3:
        condition_dist = stats.get("condition_distribution", {})
        total_conditions = sum(condition_dist.values()) if condition_dist else 0
        st.metric("Study Conditions", len(condition_dist))
    
    with col4:
        daily_completions = stats.get("daily_completions", {})
        total_completions = sum(daily_completions.values()) if daily_completions else 0
        st.metric("Total Day Completions", total_completions)
    
    # Condition distribution chart
    if condition_dist:
        st.markdown("### Study Condition Distribution")
        condition_df = pd.DataFrame(list(condition_dist.items()), columns=["Condition", "Count"])
        st.bar_chart(condition_df.set_index("Condition"))
    
    # Daily completion progress
    if daily_completions:
        st.markdown("### Daily Completion Progress")
        completion_df = pd.DataFrame(list(daily_completions.items()), columns=["Day", "Completions"])
        completion_df["Day"] = completion_df["Day"].astype(int)
        completion_df = completion_df.sort_values("Day")
        st.line_chart(completion_df.set_index("Day"))
    
    # Participant lookup
    st.markdown("### Participant Lookup")
    participant_id = st.text_input("Enter Participant ID:", placeholder="e.g., abc12345")
    
    if participant_id and st.button("Load Participant Data"):
        participant_data = get_participant_data(participant_id)
        
        if not participant_data:
            st.error(f"No data found for participant: {participant_id}")
        else:
            st.success(f"Data loaded for participant: {participant_id}")
            
            # Participant info
            if participant_data.get("participant"):
                st.markdown("#### Participant Info")
                participant_info = participant_data["participant"]
                info_df = pd.DataFrame([participant_info])
                st.dataframe(info_df, use_container_width=True)
            
            # Sessions
            if participant_data.get("sessions"):
                st.markdown("#### Sessions")
                sessions_df = pd.DataFrame(participant_data["sessions"])
                st.dataframe(sessions_df, use_container_width=True)
            
            # Daily submissions
            if participant_data.get("daily_submissions"):
                st.markdown("#### Daily Submissions")
                submissions_df = pd.DataFrame(participant_data["daily_submissions"])
                st.dataframe(submissions_df, use_container_width=True)
            
            # Recent interactions (last 20)
            if participant_data.get("interactions"):
                st.markdown("#### Recent Interactions (Last 20)")
                interactions_df = pd.DataFrame(participant_data["interactions"])
                recent_interactions = interactions_df.tail(20).sort_values("timestamp", ascending=False)
                st.dataframe(recent_interactions, use_container_width=True)
    
    # Data export
    st.markdown("### Data Export")
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("Export All Data (JSON)", type="primary"):
            all_data = export_all_data()
            if all_data:
                json_data = json.dumps(all_data, indent=2, default=str)
                st.download_button(
                    "📥 Download JSON",
                    data=json_data,
                    file_name=f"ems_study_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json",
                    use_container_width=True
                )
                st.success(f"Exported data for {len(all_data)} participants")
            else:
                st.error("No data to export")
    
    with col2:
        if st.button("Export Statistics (CSV)"):
            # Create a summary CSV
            summary_data = []
            for pid_data in export_all_data():
                if pid_data.get("participant"):
                    participant = pid_data["participant"]
                    sessions = len(pid_data.get("sessions", []))
                    submissions = len(pid_data.get("daily_submissions", []))
                    interactions = len(pid_data.get("interactions", []))
                    
                    summary_data.append({
                        "participant_id": participant["participant_id"],
                        "condition": participant["condition"],
                        "first_access": participant["first_access"],
                        "last_access": participant["last_access"],
                        "total_sessions": participant["total_sessions"],
                        "session_count": sessions,
                        "days_completed": submissions,
                        "total_interactions": interactions
                    })
            
            if summary_data:
                summary_df = pd.DataFrame(summary_data)
                csv_data = summary_df.to_csv(index=False)
                st.download_button(
                    "📥 Download CSV",
                    data=csv_data,
                    file_name=f"ems_study_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                    use_container_width=True
                )
                st.success(f"Exported summary for {len(summary_data)} participants")
            else:
                st.error("No data to export")

if __name__ == "__main__":
    st.set_page_config(page_title="EMS Admin Panel", page_icon="📊", layout="wide")
    render_admin_panel()
