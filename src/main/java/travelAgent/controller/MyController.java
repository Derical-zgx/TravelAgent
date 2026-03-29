package travelAgent.controller;

import jakarta.annotation.Resource;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.beans.factory.annotation.Qualifier;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestMethod;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.multipart.MultipartFile;
import reactor.core.publisher.Flux;
import travelAgent.service.impl.ChatServiceImpl;
import travelAgent.service.impl.FileServiceImpl;
import travelAgent.vo.Result;

@RestController
public class MyController {

    @Autowired
    private FileServiceImpl fileService;
    @Autowired
    private ChatServiceImpl chatService;

    @Resource
//    @Qualifier("openAiChatClient")
    @Qualifier("deepSeekChatClient")
    private ChatClient chatClient;

    //对话接口
    @RequestMapping(method = RequestMethod.GET, path = "/ai")
    public Flux<String> chat(String input){
//        return chatClient.prompt(input).stream().content();
        return chatService.chat(input);
    }

    //上传文档接口
    @RequestMapping(method = RequestMethod.POST, path = "/post")
    public Result<String> upload(MultipartFile file, String city, String category){
        if (file.isEmpty())
            return Result.error("文件不能为空");
        fileService.upload(file, city, category);
        return Result.success();
    }
}
