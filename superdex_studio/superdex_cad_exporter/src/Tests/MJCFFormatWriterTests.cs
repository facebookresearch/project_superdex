/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

using System.Text;
using System.Xml;

using CADRobotExporter.Export;
using CADRobotExporter.RobotDescription;
using CADRobotExporter.RobotExport;
using Xunit;

namespace CADRobotExporter.Tests
{
    public class MJCFFormatWriterTests
    {
        [Theory]
        [InlineData("mochi.h5")]
        [InlineData("MOCHI.H5")]
        [InlineData("stl")]
        public void SuperDexMeshes_UseExportedPathsAndMatchingAssetNames(string collisionExtension)
        {
            var robot = new Robot { Name = "part" };
            robot.BaseLink.Name = "base.v2";
            var package = new RobotPackage(robot.Name, "", FolderStructure.SuperDex);
            const string visualName = "base.v2_render";
            const string collisionName = "base.v2_collision";
            robot.BaseLink.Visual.Geometry.Mesh.Filename = package.MeshesDirectory + visualName + ".glb";
            robot.BaseLink.Collision.Geometry.Mesh.Filename = package.CollisionMeshesDirectory + collisionName + "." + collisionExtension;

            var xml = new StringBuilder();
            using (var writer = new MJCFFormatWriter(XmlWriter.Create(xml), FolderStructure.SuperDex))
            {
                writer.WriteRobot(robot);
            }
            var doc = new XmlDocument();
            doc.LoadXml(xml.ToString());

            Assert.Equal("render/" + visualName + ".glb", doc.SelectSingleNode("/mujoco/asset/mesh[@name='" + visualName + "']/@file")?.Value);
            Assert.Equal("collision/" + collisionName + "." + collisionExtension, doc.SelectSingleNode("/mujoco/asset/mesh[@name='" + collisionName + "']/@file")?.Value);
            Assert.Equal(visualName, doc.SelectSingleNode("/mujoco/worldbody/body/geom[@class='visual']/@mesh")?.Value);
            Assert.Equal(collisionName, doc.SelectSingleNode("/mujoco/worldbody/body/geom[@class='collision']/@mesh")?.Value);
        }
    }
}
