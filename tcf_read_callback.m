function [U,p,x1,x2,x3] = tcf_read_callback(filename, tstep)
    [x1,x2,x3] = shenfun_read_mesh(filename);
    U = shenfun_read_velocity(filename, tstep);
    % pad wall values with zero
    x1= [1; x1; -1];
    U = padarray(U,[1 0 0 0],0,'both');
    % row vector
    x1=x1(:)';
    x2=x2(:)';
    x3=x3(:)';
    p = nan(size(U,1:3));
end