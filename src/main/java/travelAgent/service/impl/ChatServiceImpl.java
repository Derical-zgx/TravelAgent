package travelAgent.service.impl;

import com.fasterxml.jackson.databind.ObjectMapper;
import jakarta.annotation.Resource;
import lombok.extern.slf4j.Slf4j;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.document.Document;
import org.springframework.ai.rag.Query;
import org.springframework.ai.rag.advisor.RetrievalAugmentationAdvisor;
import org.springframework.ai.rag.generation.augmentation.ContextualQueryAugmenter;
import org.springframework.ai.rag.retrieval.search.VectorStoreDocumentRetriever;
import org.springframework.ai.vectorstore.VectorStore;
import org.springframework.ai.vectorstore.filter.Filter;
import org.springframework.ai.vectorstore.filter.FilterExpressionBuilder;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.beans.factory.annotation.Qualifier;
import org.springframework.stereotype.Service;
import reactor.core.publisher.Flux;
import travelAgent.retriever.TavilyDocumentRetriever;
import travelAgent.vo.QueryAnalysis;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;

@Slf4j
@Service
public class ChatServiceImpl {

    @Autowired
    private VectorStore vectorStore;

    @Resource
    @Qualifier("openAiChatClient")
    private ChatClient chatClient;

    @Resource
    @Qualifier("deepSeekChatClient")
    private ChatClient preClient;

    @Autowired
    private TavilyDocumentRetriever tavilyRetriever;

    private final ObjectMapper objectMapper = new ObjectMapper();

    private static final int RRF_K = 60;

    /**
     * Reciprocal Rank Fusion
     * 将 pgvector 和 Tavily 两路排名融合成一个统一排名
     */
    private List<Document> rrfRerank(List<Document> pgDocs, List<Document> tavilyDocs) {
        Map<String, Double> scores  = new HashMap<>();
        Map<String, Document> index = new HashMap<>();

        // pgvector 组按原始顺序计分（已按相似度排好）
        for (int i = 0; i < pgDocs.size(); i++) {
            Document doc = pgDocs.get(i);
            String   id  = doc.getId();
            scores.put(id, scores.getOrDefault(id, 0.0) + 1.0 / (RRF_K + i + 1));
            index.put(id, doc);
        }

        // Tavily 组按原始顺序计分（已按 Tavily 相关性排好）
        for (int i = 0; i < tavilyDocs.size(); i++) {
            Document doc = tavilyDocs.get(i);
            String   id  = doc.getId();
            scores.put(id, scores.getOrDefault(id, 0.0) + 1.0 / (RRF_K + i + 1));
            index.put(id, doc);
        }

        // 按 RRF 分数降序排列，取 top-5 给 qwen
        return scores.entrySet().stream()
                .sorted(Map.Entry.<String, Double>comparingByValue().reversed())
                .limit(5)
                .peek(e -> index.get(e.getKey())
                        .getMetadata()
                        .put("rrf_score", e.getValue()))
                .map(e -> index.get(e.getKey()))
                .collect(Collectors.toList());
    }

    public QueryAnalysis analyze(String input){
        String raw = preClient.prompt()
                .system("""
                            你是一个旅游助手的请求分析器，需要完成两件事并输出 JSON：
                            
                            【第一件事：意图分类】
                            intent 只能是以下四个值之一：
                            - KNOWLEDGE：咨询景点介绍、门票、攻略、美食、住宿、气候等知识性问题
                                         例："西湖有什么好玩的" / "故宫怎么买票" / "成都有什么好吃的"
                            - TICKET：查询或购买高铁、火车、机票的班次、余票、时刻表
                                      例："北京到上海明天有高铁吗" / "查一下广州到深圳的车票"
                            - NAVIGATION：导航、查路线、查距离、搜索周边设施
                                          例："从酒店去故宫怎么走" / "西湖附近有哪些停车场"
                            - PLANNING：规划包含天数或多个目的地的完整出行行程
                                        例："帮我规划三天杭州行程" / "五一去云南玩一周怎么安排"
                            
                            【第二件事：查询改写】
                            将用户的口语化输入改写为更适合检索和回答的专业表述：
                            - KNOWLEDGE / PLANNING：扩展为包含景点名、关键属性词的检索友好句子
                              原始："故宫好不好玩" → 改写："北京故宫游览体验 景点推荐 门票价格 开放时间 参观攻略"
                            - TICKET：补全出发地、目的地、日期等要素
                              原始："明天北京到上海高铁" → 改写："查询明天北京南站至上海虹桥高铁班次余票时刻表"
                            - NAVIGATION：明确起点终点和需求
                              原始："去故宫怎么走" → 改写："导航从当前位置到北京故宫最优路线公共交通方式"
                            
                            【城市提取】
                            只取最主要的一个城市，未提及则为 null
                            
                            【输出格式】
                            只输出一行 JSON，不要解释、不要 markdown：
                            {"intent":"KNOWLEDGE","city":"北京","rewrittenQuery":"北京故宫游览体验 景点推荐 门票价格 开放时间"}
                            """)
                .user(input)
                .call()
                .content();
        try {
            // 剥掉 DeepSeek R1 的思维链 <think>...</think>
            String json = raw.replaceAll("(?s)<think>.*?</think>", "").trim();
            // 再剥掉可能的 markdown 代码块
            json = json.replaceAll("```json", "").replaceAll("```", "").trim();
            return objectMapper.readValue(json, QueryAnalysis.class);
        } catch (Exception e) {
            // 解析失败时兜底，走知识问答分支
            log.warn("QueryAnalysis parse failed, fallback to default. raw={}", raw);
            // 三个字段都要给：intent、city、rewrittenQuery
            return new QueryAnalysis(QueryAnalysis.TravelIntent.KNOWLEDGE, null, input);
        }
    }

    public Flux<String> chat(String input){

        // Step 1：DeepSeek分析用户意图和意图改写
        log.info("Deepseek分析用户意图中...");
        QueryAnalysis analysis = analyze(input);
        log.info("QueryAnalysis result: {}", analysis);

        String query = analysis.rewrittenQuery() != null
                ? analysis.rewrittenQuery()
                : input;

        // Step 2：路由，把 input 和 city 交给对应的执行分支
        return switch (analysis.intent()) {
            case KNOWLEDGE, PLANNING -> ragChat(query, analysis.city());
            case TICKET, NAVIGATION  -> directChat(query);
        };
    }

    public Flux<String> ragChat(String input, String city){
        log.info("qwen输入:\n input:{} city{}", input, city);
        Query query = new Query(input);
        // --- pgvector：精选知识库，按城市过滤 ---
        VectorStoreDocumentRetriever.Builder pgBuilder = VectorStoreDocumentRetriever
                .builder()
                .vectorStore(vectorStore)
                .topK(5);

        // 有城市才加过滤，没有就全库搜搜
        if (city != null && !city.isBlank()){
            //管理端上传文档时标记metadata，检索时按城市过滤提升精度
            FilterExpressionBuilder builder = new FilterExpressionBuilder();
            Filter.Expression expression = builder.eq("city", city).build();
            pgBuilder.filterExpression(expression);
        }

        List<Document> pgDocs = pgBuilder.build().retrieve(query);
        pgDocs.forEach(d -> d.getMetadata().put("source_type", "vector_store"));
        log.info("pgvector retrieved {} docs", pgDocs.size());

        // --- Tavily：实时网络搜索 ---
        List<Document> tavilyDocs = tavilyRetriever.retrieve(query);
        log.info("Tavily retrieved {} docs", tavilyDocs.size());

        // --- 合并两路 ---
        // 旧策略：简单合并
//        List<Document> combined = new ArrayList<>();
//        combined.addAll(pgDocs);     // 精选内容优先放前面
//        combined.addAll(tavilyDocs);
        // 新策略：
        // RRF
        List<Document> combined = rrfRerank(pgDocs, tavilyDocs);
        //判空
        if (combined.isEmpty()) {
            log.warn("Both sources empty, fallback to directChat");
            return directChat(input);
        }

        log.info("After RRF rerank: {} docs", combined.size());
        // 打印每条文档的摘要，方便排查
        combined.forEach(doc -> log.info(
                "[{}] source={} rrf_score={} title={} content={}...",
                combined.indexOf(doc) + 1,
                doc.getMetadata().get("source_type"),
                doc.getMetadata().get("rrf_score"),
                doc.getMetadata().get("title"),
                doc.getText().length() > 80
                        ? doc.getText().substring(0, 80)   // 只打前80个字符
                        : doc.getText()
        ));

        // 给文档内容头部注入来源信息
        List<Document> annotated = combined.stream()
                .map(doc -> {
                    String sourceType = (String) doc.getMetadata().getOrDefault("source_type", "unknown");
                    String title      = (String) doc.getMetadata().getOrDefault("title", "");
                    String url        = (String) doc.getMetadata().getOrDefault("url",   "");
                    String sourceTag = "vector_store".equals(sourceType)
                            ? String.format("【精选攻略】%s\n", title.isBlank() ? "" : title + " - ")
                            : String.format("【网络搜索】%s\n%s\n", title, url);
                    return new Document(sourceTag + doc.getText(), doc.getMetadata());
                })
                .collect(Collectors.toList());

        return chatClient.prompt()
                .user(input)
                .advisors(
                        RetrievalAugmentationAdvisor.builder()
                                .documentRetriever(
                                        q -> annotated
                                )
                                .queryAugmenter(
                                        ContextualQueryAugmenter.builder()
                                                .allowEmptyContext(true)
                                                .build()
                                )
                                .build()
                )
                .stream()
                .content();
    }

    public Flux<String> directChat(String input){
        return chatClient.prompt()
                .user(input)
                .stream()
                .content();
    }
}
