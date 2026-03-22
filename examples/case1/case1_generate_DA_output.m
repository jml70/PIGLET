function case1_generate_DA_output(V, resultFile)
% Script for DA Challenges output writing (example of the First DA challenge dataset)

% Mesh extent and number of points in each direction

Xlin = V.x1vec;
Ylin = V.x2vec;
Zlin = V.x3vec;

% 3D mesh: first index describes variation in X, second in Y, third in Z
[X,Y,Z] = ndgrid(Xlin,Ylin,Zlin);%meshgrid(Ylin,Xlin,Zlin);

VX = V.ui_recon(:,:,:,1);
VY = V.ui_recon(:,:,:,2);
VZ = V.ui_recon(:,:,:,3);
dVXdX = V.vgt(:,:,:,1,1);
dVXdY = V.vgt(:,:,:,1,2);
dVXdZ = V.vgt(:,:,:,1,3);
dVYdX = V.vgt(:,:,:,2,1);
dVYdY = V.vgt(:,:,:,2,2);
dVYdZ = V.vgt(:,:,:,2,3);
dVZdX = V.vgt(:,:,:,3,1);
dVZdY = V.vgt(:,:,:,3,2);
dVZdZ = V.vgt(:,:,:,3,3);
p = V.p_recon;

%If not in that format already, write/interpolate your results into the 3D numpy arrays for velocity, velocity gradient and pressure, etc.
%VX = ...
%VY = ...
%...
%p = ...

% Pressure normalization: in the First DA challenge, this is with respect to (X,Y,Z)=(0,0.2,0.01)
% in the second DA challenge, this is with respect to (X,Y,Z)=(0,0.1,0.1)
p = p-p(1,1,1);

% At file writing, convert the 3D arrays to a 1D linear array with ordering as requested in the instructions.
% 
% Note that VXout = VX(:) is equivalent to e.g.
% 
% ii=1
% for k= 1:length(Zlin)
%     for j =1:length(Ylin)
%         for k =1:length(Xlin)
%             VXout(ii) = VX(i,j,k)
%             ii = ii+1
%          end
%     end
% end

h5create(resultFile,'/VX',length(VX(:)));
h5write(resultFile,'/VX',VX(:));
h5create(resultFile,'/VY',length(VY(:)));
h5write(resultFile,'/VY',VY(:));
h5create(resultFile,'/VZ',length(VZ(:)));
h5write(resultFile,'/VZ',VZ(:));

h5create(resultFile,'/dVXdX',length(dVXdX(:)));
h5write(resultFile,'/dVXdX',dVXdX(:));
h5create(resultFile,'/dVYdX',length(dVYdX(:)));
h5write(resultFile,'/dVYdX',dVYdX(:));
h5create(resultFile,'/dVZdX',length(dVZdX(:)));
h5write(resultFile,'/dVZdX',dVZdX(:));

h5create(resultFile,'/dVXdY',length(dVXdY(:)));
h5write(resultFile,'/dVXdY',dVXdY(:));
h5create(resultFile,'/dVYdY',length(dVYdY(:)));
h5write(resultFile,'/dVYdY',dVYdY(:));
h5create(resultFile,'/dVZdY',length(dVZdY(:)));
h5write(resultFile,'/dVZdY',dVZdY(:));

h5create(resultFile,'/dVXdZ',length(dVXdZ(:)));
h5write(resultFile,'/dVXdZ',dVXdZ(:));
h5create(resultFile,'/dVYdZ',length(dVYdZ(:)));
h5write(resultFile,'/dVYdZ',dVYdZ(:));
h5create(resultFile,'/dVZdZ',length(dVZdZ(:)));
h5write(resultFile,'/dVZdZ',dVZdZ(:));

h5create(resultFile,'/p',length(p(:)));
h5write(resultFile,'/p',p(:));


% display contents of created file
h5disp(resultFile);

