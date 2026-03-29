package travelAgent.vo;

public record QueryAnalysis(TravelIntent intent,
                            String city,
                            String rewrittenQuery) {
    public enum TravelIntent {
        KNOWLEDGE,   // 景点/攻略/美食/住宿
        TICKET,      // 火车票/机票
        NAVIGATION,  // 导航/路线
        PLANNING     // 多天行程规划
    }
}