package travelAgent.vo;

public record QueryAnalysis(TravelIntent intent,
                            String city,
                            String ragQuery,      // 给 pgvector 语义检索，自然语言风格
                            String tavilyQuery    // 给 Tavily 网络搜索，搜索引擎风格
) {
    public enum TravelIntent {
        KNOWLEDGE,   // 景点/攻略/美食/住宿
        TICKET,      // 火车票/机票
        NAVIGATION,  // 导航/路线
        PLANNING     // 多天行程规划
    }
}