package travelAgent.service;

import org.springframework.web.multipart.MultipartFile;

public interface FileService {

    public void upload(MultipartFile file, String city, String category);
}
